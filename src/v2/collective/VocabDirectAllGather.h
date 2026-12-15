/**
 * @file VocabDirectAllGather.h
 * @brief Direct row-major column-shard placement streaming PeerPush AllGather (Wave-3 H-4 / Track 25B).
 *
 * Eliminates the `rank_major` staging bank (`M * V * 4` bytes) and the separate
 * `assembleLiveColumnShardsFP32` transpose kernel (`1.987 MB / live row` wasted
 * VRAM traffic on QFN `V = 248,320`) by streaming `[live_rows, local_vocab]`
 * shards over direct P2P PeerPush in 2D `(row, col_tile)` tiles and placing
 * both own and received peer slices directly into final row-major layout:
 *   `output[row * (participants * columns) + peer * columns + col]`.
 *
 * Preserves every raw 32-bit pattern (including `-0.0f` and NaN payloads),
 * leaves inactive tail rows `>= live_rows` untouched, records exact outgoing
 * useful payload bytes `(participants - 1) * live_rows * columns * 4`, and
 * interoperates cleanly with existing CUDA Bulk128/LL64 and ROCm Mode-1/2/3
 * PeerPush collectives over the already-admitted `PeerPushBinding` resources.
 */
#pragma once

#include "collective/PeerPushReduction.h"

#include <climits>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace llaminar2
{
    inline constexpr std::size_t kCUDAVocabDirectShardElems = PeerPushLayout::elements_per_block;      // 1024 floats = 4 KB/block
    inline constexpr std::size_t kROCmVocabDirectShardElems = 2u * PeerPushLayout::elements_per_block; // 2048 floats = 8 KB/block
    inline constexpr std::size_t kROCmVocabDirectMaxBlocks = 60u;

    /**
     * @brief Check whether a prepared PeerPushBinding admits direct row-major vocabulary allgather.
     *
     * Validates binding ownership, participant geometry, overflow-free byte extents,
     * and inbox capacity without dereferencing any device memory.
     */
    [[nodiscard]] inline bool canUseVocabDirectAllGather(
        const PeerPushBinding &binding,
        std::size_t rows,
        std::size_t columns,
        bool is_rocm) noexcept
    {
        if (!binding.endpoints || !binding.abort ||
            binding.layout.participants < 2 ||
            binding.rank < 0 || binding.rank >= binding.layout.participants ||
            rows == 0u || rows > static_cast<std::size_t>(INT32_MAX) ||
            columns == 0u ||
            binding.layout.blocks == 0u ||
            binding.layout.bank_elements / PeerPushLayout::elements_per_block != binding.layout.blocks)
        {
            return false;
        }
        const std::size_t participants = static_cast<std::size_t>(binding.layout.participants);
        if (columns > (std::numeric_limits<std::size_t>::max() / sizeof(float)) / participants / rows)
            return false;
        if (is_rocm)
        {
            const std::size_t pm1 = participants - 1u;
            const std::size_t min_shard = PeerPushLayout::elements_per_block;
            if (participants * binding.layout.bank_elements < pm1 * min_shard)
                return false;
        }
        return true;
    }

    /**
     * @brief Enqueue bit-exact CUDA direct row-major column-shard PeerPush AllGather on one stream.
     * @param binding Prepared PeerPushBinding exported by the owning LocalTP context.
     * @param input Disjoint local FP32 shard (`[rows, columns]`, row-major).
     * @param output Disjoint complete FP32 logits (`[rows, participants * columns]`, row-major).
     * @param live_rows Optional device-owned live row prefix count (`<= rows`); null means all `rows`.
     * @param rows Retained row capacity.
     * @param columns Exact local vocabulary shard width.
     * @param payload_bytes Optional device-only outgoing byte receipt (`(P - 1) * live * columns * 4`).
     * @param stream Exact non-null CUDA stream.
     * @return True if arguments and launch succeeded.
     */
    bool launchCUDAVocabDirectAllGatherFP32(
        const PeerPushBinding &binding,
        const float *input,
        float *output,
        const std::int32_t *live_rows,
        std::size_t rows,
        std::size_t columns,
        unsigned long long *payload_bytes,
        int device_ordinal,
        void *stream);

    /**
     * @brief Enqueue bit-exact ROCm direct row-major column-shard PeerPush AllGather on one stream.
     * @param binding Prepared PeerPushBinding exported by the owning LocalTP context.
     * @param input Disjoint local FP32 shard (`[rows, columns]`, row-major).
     * @param output Disjoint complete FP32 logits (`[rows, participants * columns]`, row-major).
     * @param live_rows Optional device-owned live row prefix count (`<= rows`); null means all `rows`.
     * @param rows Retained row capacity.
     * @param columns Exact local vocabulary shard width.
     * @param payload_bytes Optional device-only outgoing byte receipt (`(P - 1) * live * columns * 4`).
     * @param device_ordinal Physical HIP device ordinal owning this participant.
     * @param stream Exact non-null HIP stream.
     * @return True if arguments and launch succeeded.
     */
    bool launchROCmVocabDirectAllGatherFP32(
        const PeerPushBinding &binding,
        const float *input,
        float *output,
        const std::int32_t *live_rows,
        std::size_t rows,
        std::size_t columns,
        unsigned long long *payload_bytes,
        int device_ordinal,
        void *stream);
} // namespace llaminar2
