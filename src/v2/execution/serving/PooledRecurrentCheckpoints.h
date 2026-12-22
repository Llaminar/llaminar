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
 * An image is optional cache content. When the slab is full and no idle record
 * can give one back, a boundary is simply not reusable; a request never fails
 * and never recomputes history to invent a checkpoint.
 */
#pragma once

#include "execution/serving/CPUServingRecurrentStateBank.h"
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
     */
    struct PooledCheckpointPolicy
    {
        int page_tokens = 0;          ///< Positive prefix page size.
        bool prompt_end = false;      ///< Terminal logits are retained, so the exact end is reusable.

        /** @return Strictly increasing boundaries after @p restored, at most @p prompt. */
        std::vector<int> boundaries(int prompt, int restored) const;
        /** @return Whether @p tokens is a sparse frontier, stable across growing prompts. */
        bool sparseFrontier(int tokens) const noexcept;
        /** @return Images one record can hold: sparse, inherited, tail and prompt end. */
        std::size_t imagesPerRecord(int context) const;
    };

    /** @brief Fixed-capacity slab of immutable complete-seat recurrent images. */
    class PooledRecurrentCheckpointBank final
    {
    public:
        /** @brief Shared reference to one image; the last one returns its slab cell. */
        using Image = std::shared_ptr<const std::size_t>;

        /**
         * @param seats Live state bank the images are copied from and to; must outlive captures.
         * @param images Admitted image count; zero keeps no checkpoint.
         * @param device CPU allocator that admitted the slab.
         * @param authority Rank-local physical memory authority.
         */
        PooledRecurrentCheckpointBank(CPUServingRecurrentStateBank &seats, std::size_t images,
                                      DeviceId device, std::shared_ptr<PhysicalMemoryAuthority> authority);
        PooledRecurrentCheckpointBank(const PooledRecurrentCheckpointBank &) = delete;
        PooledRecurrentCheckpointBank &operator=(const PooledRecurrentCheckpointBank &) = delete;

        /** @return An immutable copy of one committed seat, or empty when the slab is full. */
        Image capture(int seat);
        /** @brief Copy an image into an exclusive seat. @return False for an invalid seat or image. */
        bool restore(int seat, const Image &image);
        /** @return One layer of an image as a typed durable section. */
        PagedKVSection section(const Image &image, int index, RecurrentPrefixBoundary boundary) const;
        /** @return Serialized bytes of section(), without building it. */
        std::size_t sectionBytes(const Image &image, int index) const;

        CPUServingRecurrentStateBank &seats() const noexcept { return seats_; }
        std::size_t capacity() const noexcept { return capacity_; }
        std::size_t available() const noexcept { return free_.size(); }

    private:
        std::span<const float> image(std::size_t cell) const;
        CPUServingRecurrentStateBank &seats_;
        const std::size_t capacity_;
        const std::size_t floats_; ///< Complete seat extent.
        AlignedVector<float> slab_;
        std::vector<std::size_t> free_;
    };
} // namespace llaminar2
