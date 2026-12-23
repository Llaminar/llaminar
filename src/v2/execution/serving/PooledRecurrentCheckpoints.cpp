/**
 * @file PooledRecurrentCheckpoints.cpp
 * @brief Boundary policy and image custody of pooled recurrent prefix checkpoints.
 */
#include "execution/serving/PooledRecurrentCheckpoints.h"

#include "memory/CPUStorageRoot.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace llaminar2
{
    namespace
    {
        constexpr std::int64_t kFirstSparseFrontier = 4096;

        /** @brief First sparse frontier, rounded up to a complete page. */
        std::int64_t firstFrontier(int page)
        {
            return (kFirstSparseFrontier + page - 1) / page * page;
        }
    } // namespace

    std::vector<int> PooledCheckpointPolicy::boundaries(int prompt, int restored,
        std::span<const std::pair<int, int>> whole) const
    {
        if (page_tokens <= 0 || prompt <= 0 || restored < 0 || restored > prompt)
            throw std::invalid_argument("Recurrent checkpoints require a valid prompt, restored boundary and page");
        std::vector<int> result;
        const auto divided = [&](std::int64_t end) -> const std::pair<int, int> * {
            for (const auto &range : whole)
                if (range.first < end && end < range.second) return &range;
            return nullptr;
        };
        int tail = (prompt - 1) / page_tokens * page_tokens;
        while (const auto *range = divided(tail - mtp)) tail = (range->first + mtp) / page_tokens * page_tokens;
        for (auto frontier = firstFrontier(page_tokens); frontier < tail; frontier *= 2)
            if (frontier - mtp > restored && !divided(frontier - mtp)) result.push_back(static_cast<int>(frontier) - mtp);
        if (tail - mtp > restored) result.push_back(tail - mtp);
        if (prompt_end && prompt > restored) result.push_back(prompt);
        return result;
    }

    bool PooledCheckpointPolicy::sparseFrontier(int tokens) const noexcept
    {
        if (page_tokens <= 0) return false;
        for (auto frontier = firstFrontier(page_tokens); frontier - mtp <= tokens; frontier *= 2)
            if (frontier - mtp == tokens) return true;
        return false;
    }

    std::size_t PooledCheckpointPolicy::imagesPerRecord(int context) const
    {
        if (page_tokens <= 0 || context <= 0)
            throw std::invalid_argument("Recurrent checkpoints require a positive context and page");
        std::size_t count = 2u + (prompt_end ? 1u : 0u); // Inherited boundary, tail and prompt end.
        for (auto frontier = firstFrontier(page_tokens); frontier < context; frontier *= 2)
            ++count;
        return count;
    }

    PooledRecurrentCheckpointBank::PooledRecurrentCheckpointBank(IServingSeatState &seats,
        std::size_t images, DeviceId device, std::shared_ptr<PhysicalMemoryAuthority> authority)
        : seats_(seats), capacity_(images), floats_(seats.seatFloats())
    {
        if (!floats_ || images > std::numeric_limits<std::size_t>::max() / floats_)
            throw std::invalid_argument("Recurrent checkpoint slab size is not representable");
        if (images)
            slab_ = CPUStorageRoot<float>(images * floats_, PhysicalMemoryOwner::PrefixHostTier, device)
                .allocate(std::move(authority));
        free_.reserve(images);
        for (std::size_t cell = images; cell-- > 0;) free_.push_back(cell);
    }

    PooledRecurrentCheckpointBank::Image PooledRecurrentCheckpointBank::allocate()
    {
        if (free_.empty()) return {};
        auto owned = std::unique_ptr<const Cell>(new Cell{free_.back(), {}});
        // From here the deleter owns the cell, even if the control block
        // allocation fails. free_ is reserved for every cell: no throw.
        free_.pop_back();
        return Image(owned.release(), [this](const Cell *held) {
            free_.push_back(held->index);
            delete held;
        });
    }

    PooledRecurrentCheckpointBank::Image PooledRecurrentCheckpointBank::capture(int seat)
    {
        auto image = allocate();
        if (image && !seats_.copySeat(seat, {slab_.data() + image->index * floats_, floats_}))
            throw std::logic_error("Recurrent checkpoint capture names an unadmitted seat");
        return image;
    }

    std::span<std::byte> PooledRecurrentCheckpointBank::target(const Image &image)
    {
        if (!image || image.use_count() != 1)
            throw std::logic_error("Recurrent checkpoint memory is already shared");
        return std::as_writable_bytes(std::span(slab_.data() + image->index * floats_, floats_));
    }

    std::span<const std::byte> PooledRecurrentCheckpointBank::bytes(const Image &image) const
    {
        if (!image) throw std::invalid_argument("Recurrent checkpoint has no resident image");
        return std::as_bytes(std::span(slab_.data() + image->index * floats_, floats_));
    }

    bool PooledRecurrentCheckpointBank::restore(int seat, const Image &source)
    {
        return source && seats_.loadSeat(seat, {slab_.data() + source->index * floats_, floats_});
    }
} // namespace llaminar2
