#pragma once
/** @file DeepSeekV4FusedWoAOperandLayout.h
 * @brief Disjoint group-major BF16 Wo-a operand carved from the original attention backing.
 *
 * Fused sparse readers still own the decoded-KV bank while writing Wo-a.
 * Therefore the two views cannot live in the serial launch-scratch alias
 * region at the same time. This layout consumes only the existing attention
 * backing, with one group-major TMA plane and no additional physical lease.
 */
#include "DeepSeekV4PrefillOutputWorkspace.h"
#include <cstdint>

namespace llaminar2::deepseek4
{
    class FusedWoAOperandLayout final
    {
    public:
        /** @brief Validate original local output-head and Wo-a group geometry and the offered physical bytes. */
        static FusedWoAOperandLayout bind(unsigned capacity, unsigned heads, unsigned head_dim,
            unsigned groups, unsigned group_reduction, std::size_t backing_bytes)
        {
            if (!capacity || !heads || !head_dim || head_dim % 2u ||
                !groups || heads % groups || !group_reduction || group_reduction % kSplitOutputReduction ||
                std::uint64_t(heads / groups) * head_dim != group_reduction)
                throw std::invalid_argument("DeepSeek-V4 fused Wo-a requires exact aligned original local head groups");
            // TMA bounds the row coordinate independently of the group. Even
            // a single-row capture needs just one BF16 row per group; rows
            // outside this physical extent are zero-filled by the descriptor.
            const auto group_rows = capacity;
            const auto width = std::uint64_t(groups) * group_reduction;
            if (width > backing_bytes / group_rows / sizeof(std::uint16_t))
                throw std::invalid_argument("DeepSeek-V4 fused Wo-a does not fit the original attention backing");
            return {group_rows, groups, heads / groups, head_dim, group_reduction};
        }

#if defined(__CUDACC__)
        __host__ __device__
#endif
        /** @brief Offset of channels [channel,channel+1] for one CTA-owned original head and live row. */
        [[nodiscard]] constexpr std::size_t operandWord(unsigned row, unsigned head, unsigned channel) const noexcept
        {
            const auto group = head / heads_per_group_, local_head = head % heads_per_group_;
            return (std::size_t(group) * rows_per_group_ + row) * group_reduction_ + local_head * head_dim_ + channel;
        }

#if defined(__CUDACC__)
        __host__ __device__
#endif
        [[nodiscard]] constexpr unsigned rowsPerGroup() const noexcept { return rows_per_group_; }

        /** @brief Reject a foreign or overlapping live operand before binding TMA.
         * Empty intervals represent absent roles (e.g. decoded KV on a window layer).
         */
        void requireDisjoint(const void *plane, const void *live, std::size_t liveBytes) const
        {
            const auto first = reinterpret_cast<std::uintptr_t>(plane);
            const auto other = reinterpret_cast<std::uintptr_t>(live);
            constexpr auto limit = std::numeric_limits<std::uintptr_t>::max();
            if (!first || first % kSplitOutputAlignment || bytes() > limit - first ||
                (liveBytes && (!other || liveBytes > limit - other ||
                    (first < other + liveBytes && other < first + bytes()))))
                throw std::invalid_argument("DeepSeek-V4 fused Wo-a overlaps live storage or lacks aligned backing");
        }
        [[nodiscard]] constexpr std::size_t bytes() const noexcept
        {
            return std::size_t(rows_per_group_) * groups_ * group_reduction_ * sizeof(std::uint16_t);
        }

    private:
        constexpr FusedWoAOperandLayout(unsigned rows, unsigned groups, unsigned heads_per_group,
            unsigned head_dim, unsigned group_reduction) noexcept
            : rows_per_group_(rows), groups_(groups), heads_per_group_(heads_per_group), head_dim_(head_dim),
              group_reduction_(group_reduction) {}
        unsigned rows_per_group_, groups_, heads_per_group_, head_dim_, group_reduction_;
    };
}
