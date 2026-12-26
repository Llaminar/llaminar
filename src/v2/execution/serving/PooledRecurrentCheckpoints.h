/**
 * @file PooledRecurrentCheckpoints.h
 * @brief Immutable recurrent images at the prefix boundaries of a pooled hybrid model.
 *
 * Attention pages can be shared up to any token. Recurrent (GDN) state cannot
 * be rewound, so a hybrid prefix is reusable only at a boundary where the
 * complete recurrent state was saved while it was live. This file owns the
 * boundary policy and the images.
 *
 * Ownership. One PMA-admitted slab (PrefixHostTier) holds a fixed number of
 * complete seat images. The planner chooses that number once and seals it in
 * the packed plan; nothing here allocates state storage afterwards. An image
 * is written once, by capture(), and is immutable until its last reference is
 * dropped. Prefix records of a conversation share an image by reference.
 *
 * An image is optional cache content. When the slab is full and no idle prompt
 * can give one back, a boundary is simply not reusable; a request never fails
 * and never recomputes history to invent a checkpoint.
 *
 * On disk an image keeps its complete physical bytes, inactive history slots
 * included, so a restored state is byte-identical to one that stayed in RAM.
 */
#pragma once

#include "execution/prefix_cache/PooledPrefixStore.h"
#include "execution/serving/ServingSeatState.h"
#include "tensors/AlignedVector.h"

#include <cstddef>
#include <memory>
#include <span>
#include <vector>

namespace llaminar2
{
    /**
     * @brief The prompt boundaries at which recurrent state is saved.
     *
     * The same policy as the ring cache's PrefixHarvestSchedule: the last
     * complete page before the prompt end (the next turn often replaces the
     * generation marker behind it), sparse frontiers from 4096 tokens at
     * doubling distance for clients that rewrite history, and the prompt end
     * itself when its terminal logits are retained.
     *
     * With MTP a prefix can end only before a token that is equal too, because
     * its last shifted pair contains that token. A prompt that was cut at a
     * page end does not know the next token, so page boundaries lie one token
     * before the page end.
     */
    struct PooledCheckpointPolicy
    {
        int page_tokens = 0;          ///< Positive prefix page size.
        bool prompt_end = false;      ///< Terminal logits are retained, so the exact end is reusable.
        bool mtp = false;             ///< The prompt has a shifted history.

        /**
         * @return Strictly increasing boundaries after @p restored, at most @p prompt.
         * @param whole Sorted, disjoint prompt ranges. No boundary lies inside one.
         */
        std::vector<int> boundaries(int prompt, int restored, std::span<const std::pair<int, int>> whole = {}) const;
        /** @return Whether @p tokens is the boundary of a sparse frontier, stable across growing prompts. */
        bool sparseFrontier(int tokens) const noexcept;
        /** @return Images one record can hold: sparse, inherited, tail and prompt end. */
        std::size_t imagesPerRecord(int context) const;
    };

    /** @brief Fixed-capacity slab of immutable complete-seat recurrent images. */
    class PooledRecurrentCheckpointBank final
    {
    public:
        /** @brief One slab cell. Its bytes never change once a second owner can see it. */
        struct Cell
        {
            const std::size_t index;
            mutable std::weak_ptr<const StoredExtent> stored; ///< Copy of these bytes on disk, if any.
        };
        /** @brief Shared reference to one image; the last one returns its slab cell. */
        using Image = std::shared_ptr<const Cell>;

        /**
         * @param seats Live state bank the images are copied from and to; must outlive captures.
         * @param images Admitted image count; zero keeps no checkpoint.
         * @param device CPU allocator that admitted the slab.
         * @param authority Rank-local physical memory authority.
         */
        PooledRecurrentCheckpointBank(IServingSeatState &seats, std::size_t images,
                                      DeviceId device, std::shared_ptr<PhysicalMemoryAuthority> authority);
        PooledRecurrentCheckpointBank(const PooledRecurrentCheckpointBank &) = delete;
        PooledRecurrentCheckpointBank &operator=(const PooledRecurrentCheckpointBank &) = delete;

        /** @return An immutable copy of one committed seat, or empty when the slab is full. */
        Image capture(int seat);
        /** @brief Copy an image into an exclusive seat. @return False for an invalid seat or image. */
        bool restore(int seat, const Image &image);
        /** @return A cell for a state that is about to be read from disk, or empty when the slab is full. */
        Image allocate();
        /** @return Memory of a cell that no other owner can see yet. */
        std::span<std::byte> target(const Image &image);
        /** @return Complete bytes of one image. */
        std::span<const std::byte> bytes(const Image &image) const;
        /** @return Bytes of every image. */
        std::size_t imageBytes() const noexcept { return floats_ * sizeof(float); }

        IServingSeatState &seats() const noexcept { return seats_; }
        std::size_t capacity() const noexcept { return capacity_; }
        std::size_t available() const noexcept { return free_.size(); }

    private:
        IServingSeatState &seats_;
        const std::size_t capacity_;
        const std::size_t floats_; ///< Complete seat extent.
        AlignedVector<float> slab_;
        std::vector<std::size_t> free_;
    };
} // namespace llaminar2
