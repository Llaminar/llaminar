/**
 * @file PhysicalMemoryBacking.h
 * @brief Typed physical backing of one accelerator allocator.
 *
 * A discrete accelerator owns dedicated memory. An integrated accelerator
 * (for example NVIDIA GB10 or an APU) allocates from the same physical pool as
 * its host, unless firmware reserved its memory at boot: a carve-out has left the
 * host's MemTotal and is dedicated. Discovery records this from driver facts;
 * PhysicalMemoryAuthority uses it to admit the host and accelerator demand
 * jointly instead of crediting the same bytes to two independent allocators.
 */
#pragma once
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace llaminar2
{
    /** @brief Where an allocator's physical bytes come from. */
    enum class PhysicalMemoryBacking : std::uint8_t
    {
        Dedicated = 0,    ///< Separate physical memory (discrete VRAM, or the host itself).
        RankHostPool = 1, ///< Accelerator allocations consume the same rank host pool.
    };

    /**
     * @brief Classify an accelerator allocator from its driver facts.
     * @param integrated Whether the driver reports an integrated device.
     * @param allocator_total_bytes Capacity of the allocator that admission will charge.
     * @param reserved_vram_bytes Boot-time VRAM reservation, or empty when unobservable.
     * @return Dedicated only when the whole allocator lies in the reservation. An
     *         allocator that also spans host memory (GTT) shares the host pool.
     */
    [[nodiscard]] constexpr PhysicalMemoryBacking acceleratorMemoryBacking(bool integrated,
        std::size_t allocator_total_bytes, std::optional<std::size_t> reserved_vram_bytes) noexcept
    {
        const bool reserved = reserved_vram_bytes && allocator_total_bytes > 0 &&
                              allocator_total_bytes <= *reserved_vram_bytes;
        return integrated && !reserved ? PhysicalMemoryBacking::RankHostPool : PhysicalMemoryBacking::Dedicated;
    }

    /** @return Stable diagnostic and wire spelling. */
    [[nodiscard]] constexpr std::string_view toString(PhysicalMemoryBacking backing) noexcept
    {
        switch (backing)
        {
        case PhysicalMemoryBacking::Dedicated:
            return "dedicated";
        case PhysicalMemoryBacking::RankHostPool:
            return "rank_host_pool";
        }
        return "invalid";
    }

    /**
     * @brief Decode a wire value without admitting unknown backings.
     * @throws std::invalid_argument for an unknown value.
     */
    [[nodiscard]] inline PhysicalMemoryBacking physicalMemoryBackingFromWire(std::uint8_t value)
    {
        switch (value)
        {
        case static_cast<std::uint8_t>(PhysicalMemoryBacking::Dedicated):
            return PhysicalMemoryBacking::Dedicated;
        case static_cast<std::uint8_t>(PhysicalMemoryBacking::RankHostPool):
            return PhysicalMemoryBacking::RankHostPool;
        default:
            throw std::invalid_argument("Unknown physical memory backing on the wire");
        }
    }
}
