/** @file DeepSeekV4GridVisits.h
 * @brief Participant-local execution witness for the two ordered dense TP grids.
 *
 * The generation controller's model observation interval has one owner: a
 * lookup model or a DeepSeek-V4 dense TP participant, never both. Request
 * reset clears it, initial admission preserves prefill and continuation clears
 * the previous window. There is no separate trace allocation or readback.
 *
 * Every issued cooperative grid has one writer. The pre-sum → sum → post →
 * FFN publication edges serialize writers on a participant. Check the exact
 * layer/role transition, not just totals (a duplicate can mask an omission).
 * No release or progress decision depends on these diagnostic words.
 */
#pragma once
#include "kernels/common/DeviceGenerationControlLayout.h"
#include <climits>
#include <cstdint>

#if defined(__CUDACC__)
#define DSV4_VISIT_HD __host__ __device__ __forceinline__
#else
#define DSV4_VISIT_HD inline
#endif

namespace llaminar2::deepseek4
{
    enum class GridPhase { Prefill, Decode };
    enum class GridRegion { PreSum, Post };

    /** @brief Terminal counts for one phase, never estimated from registered handles. */
    struct GridTotals
    {
        int forwards{}, rows{};
        std::uint64_t pre{}, post{}, preBlocks{}, postBlocks{};
    };

    /** @brief Immutable operand of the actual work kernel, not its selector. */
    struct GridVisit
    {
        std::int32_t *words = nullptr;
        int layer = 0, layers = 0;
        bool terminalRow = false; ///< The post grid of the last layer runs on the one row that the head reads.

        static constexpr int begin = sampling_math::kDeviceGenerationControlFixedHeadCallsLow;
        static constexpr int end = sampling_math::kDeviceGenerationControlAdaptiveFailedFramesHigh + 1;
        enum Word : int
        {
            Fault, Depth, NextLayer, ExpectPost, ActiveRows, Forwards, Rows,
            Pre, PreHigh, Post, PostHigh, PreBlocks, PreBlocksHigh, PostBlocks, PostBlocksHigh, Count
        };
        static_assert(2 * Count == end - begin);

        /** @return Relative offset in the original canonical controller row. */
        static constexpr int offset(GridPhase phase) noexcept
        { return phase == GridPhase::Prefill ? begin : begin + Count; }

        /** @brief Advance one observed grid in strict execution order. Shared with the replay test. */
        template<GridRegion Region>
        DSV4_VISIT_HD void observe(int live, unsigned blocks) const noexcept
        {
            if (!words || words[Fault]) return;
            constexpr bool post = Region == GridRegion::Post;
            if (live <= 0 || !blocks || layer < 0 || layer >= layers ||
                words[NextLayer] != layer || words[ExpectPost] != int(post) ||
                (words[Depth] && words[Depth] != layers))
            {
                words[Fault] = 1;
                return;
            }
            if (!post && !layer)
            {
                words[Depth] = layers;
                words[ActiveRows] = live;
            }
            const int chunk = words[ActiveRows];
            const bool narrowed = post && terminalRow;
            if ((narrowed ? live != 1 || chunk <= 0 || layer + 1 != layers : live != chunk) || !add(post ? Post : Pre, 1u) ||
                !add(post ? PostBlocks : PreBlocks, blocks))
            {
                words[Fault] = 2;
                return;
            }
            words[ExpectPost] = !post;
            if constexpr (post)
            {
                if (layer + 1 == layers)
                {
                    if (words[Rows] > INT_MAX - chunk || words[Forwards] == INT_MAX)
                    {
                        words[Fault] = 3;
                        return;
                    }
                    words[Rows] += chunk;
                    ++words[Forwards];
                    words[ActiveRows] = 0;
                    words[NextLayer] = 0;
                }
                else words[NextLayer] = layer + 1;
            }
        }

        /** @brief Reject an incomplete sweep, stale depth, or inconsistent counters.
         * Empty phases are legal (cache hit or prefill-only response); the caller
         * must also reconcile totals with the actual request and commit ledger. */
        [[nodiscard]] static bool read(const std::int32_t *control, GridPhase phase, int depth, GridTotals &out) noexcept
        {
            if (!control || depth <= 0) return false;
            const auto *w = control + offset(phase);
            if (w[Fault] || w[NextLayer] || w[ExpectPost] || w[ActiveRows] || w[Forwards] < 0 ||
                w[Rows] < w[Forwards] || w[Depth] != (w[Forwards] ? depth : 0)) return false;
            const auto pair = [w](Word at) {
                return std::uint32_t(w[at]) | (std::uint64_t(std::uint32_t(w[at + 1])) << 32);
            };
            const GridTotals result{w[Forwards], w[Rows], pair(Pre), pair(Post), pair(PreBlocks), pair(PostBlocks)};
            const auto expected = std::uint64_t(result.forwards) * depth;
            if (result.pre != expected || result.post != expected || result.preBlocks < expected ||
                result.postBlocks < expected || (!expected && (result.rows || result.preBlocks || result.postBlocks)) ||
                (phase == GridPhase::Decode && result.rows != result.forwards)) return false;
            out = result;
            return true;
        }

    private:
        /** @brief Split unsigned addition: the second phase starts at an odd word. */
        DSV4_VISIT_HD bool add(Word at, unsigned increment) const noexcept
        {
            const auto low = std::uint32_t(words[at]) + increment;
            words[at] = static_cast<std::int32_t>(low);
            if (low >= increment) return true;
            const auto high = std::uint32_t(words[at + 1]) + 1u;
            words[at + 1] = static_cast<std::int32_t>(high);
            return high != 0;
        }
    };
}
#undef DSV4_VISIT_HD
