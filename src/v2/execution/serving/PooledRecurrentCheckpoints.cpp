/**
 * @file PooledRecurrentCheckpoints.cpp
 * @brief Boundary policy and image custody of pooled recurrent prefix checkpoints.
 */
#include "execution/serving/PooledRecurrentCheckpoints.h"

#include "kernels/cpu/attention/PagedKVSection.h"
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

    std::vector<int> PooledCheckpointPolicy::boundaries(int prompt, int restored) const
    {
        if (page_tokens <= 0 || prompt <= 0 || restored < 0 || restored > prompt)
            throw std::invalid_argument("Recurrent checkpoints require a valid prompt, restored boundary and page");
        std::vector<int> result;
        const int tail = (prompt - 1) / page_tokens * page_tokens;
        for (auto frontier = firstFrontier(page_tokens); frontier < tail; frontier *= 2)
            if (frontier > restored) result.push_back(static_cast<int>(frontier));
        if (tail > restored) result.push_back(tail);
        if (prompt_end && prompt > restored) result.push_back(prompt);
        return result;
    }

    bool PooledCheckpointPolicy::sparseFrontier(int tokens) const noexcept
    {
        if (page_tokens <= 0) return false;
        for (auto frontier = firstFrontier(page_tokens); frontier <= tokens; frontier *= 2)
            if (frontier == tokens) return true;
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

    PooledRecurrentCheckpointBank::PooledRecurrentCheckpointBank(CPUServingRecurrentStateBank &seats,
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

    std::span<const float> PooledRecurrentCheckpointBank::image(std::size_t cell) const
    {
        return {slab_.data() + cell * floats_, floats_};
    }

    PooledRecurrentCheckpointBank::Image PooledRecurrentCheckpointBank::capture(int seat)
    {
        if (free_.empty()) return {};
        const auto cell = free_.back();
        if (!seats_.copySeat(seat, {slab_.data() + cell * floats_, floats_}))
            throw std::logic_error("Recurrent checkpoint capture names an unadmitted seat");
        auto owned = std::make_unique<const std::size_t>(cell);
        // From here the deleter owns the cell, even if the control block
        // allocation fails. free_ is reserved for every cell: no throw.
        free_.pop_back();
        return Image(owned.release(), [this](const std::size_t *held) {
            free_.push_back(*held);
            delete held;
        });
    }

    bool PooledRecurrentCheckpointBank::restore(int seat, const Image &source)
    {
        return source && seats_.loadSeat(seat, image(*source));
    }

    PagedKVSection PooledRecurrentCheckpointBank::section(const Image &source, int index,
                                                          RecurrentPrefixBoundary boundary) const
    {
        if (!source) throw std::invalid_argument("Recurrent checkpoint has no resident image");
        return seats_.packLayer(image(*source), index, boundary);
    }

    std::size_t PooledRecurrentCheckpointBank::sectionBytes(const Image &source, int index) const
    {
        if (!source) throw std::invalid_argument("Recurrent checkpoint has no resident image");
        return PagedKVSectionHeader::kBytes + seats_.packedLayerBytes(image(*source), index);
    }
} // namespace llaminar2
