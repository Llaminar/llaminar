#pragma once
/** @file DeepSeekV4SharedFP8PreparedPlanes.h
 * @brief Immutable views into the admitted Gate/Up and Down weight payloads.
 */
#include "DeepSeekV4SharedArithmetic.h"
#include "DeepSeekV4SharedFP8Geometry.h"
#include <span>
#include <memory>

namespace llaminar2 { class LoadOrchestrator; }

namespace llaminar2::deepseek4 {
struct SharedFP8PreparedPlanes {
    std::span<const unsigned char> gateUpCodes, gateUpScales, downCodes, downScales;

    /** @brief Resolve either independently aligned pool payload or a slice of a triplet. */
    [[nodiscard]] static SharedFP8PreparedPlanes bind(std::span<const unsigned char> gateUp,
        std::span<const unsigned char> down)
    {
        using G = SharedFP8Geometry;
        constexpr auto gu = G::pairedGateUpPlane();
        constexpr auto d = G::weightPlane(G::hidden, G::intermediate);
        if (!gateUp.data() || !down.data() || gateUp.size() != gu.bytes() || down.size() != d.bytes())
            throw std::invalid_argument("DeepSeek-V4 shared FP8 prepared payload extent");
        const auto a = reinterpret_cast<std::uintptr_t>(gateUp.data());
        const auto b = reinterpret_cast<std::uintptr_t>(down.data());
        if (a % 16 || b % 16 || (a <= b ? b - a < gu.bytes() : a - b < d.bytes()))
            throw std::invalid_argument("DeepSeek-V4 shared FP8 prepared payload alignment or overlap");
        return {gateUp.first(gu.codes), gateUp.last(gu.scales), down.first(d.codes), down.last(d.scales)};
    }

    [[nodiscard]] static SharedFP8PreparedPlanes fromTriplet(std::span<const unsigned char> bytes)
    {
        if (bytes.size() != SharedFP8Geometry::packedTripletBytes())
            throw std::invalid_argument("DeepSeek-V4 shared FP8 triplet allocation extent");
        constexpr auto split = SharedFP8Geometry::pairedGateUpPlane().bytes();
        return bind(bytes.first(split), bytes.subspan(split));
    }
};

/** @brief Keep the pool owner, not a second copy, alive across prepared aliases and capture. */
struct SharedFP8PreparedOwner {
    SharedFP8PreparedPlanes planes;
    std::shared_ptr<const LoadOrchestrator> poolOwner; ///< Owns the pool, not just its accounting identity.

    /** @brief Contribute the bound device operands to the retained stage signature. */
    [[nodiscard]] std::uint64_t captureSignature(std::uint64_t seed) const noexcept
    {
        const auto mix = [&](std::uint64_t value) { seed = (seed ^ value) * 1099511628211ull; };
        mix(static_cast<std::uint64_t>(SharedArithmetic::HopperFP8K128V2));
        mix(reinterpret_cast<std::uintptr_t>(this));
        for (const auto plane : {planes.gateUpCodes, planes.gateUpScales, planes.downCodes, planes.downScales})
        {
            mix(reinterpret_cast<std::uintptr_t>(plane.data()));
            mix(plane.size());
        }
        return seed;
    }

    [[nodiscard]] static SharedFP8PreparedOwner bind(std::span<const unsigned char> gateUp,
        std::span<const unsigned char> down, std::shared_ptr<const LoadOrchestrator> pool)
    {
        if (!pool) throw std::invalid_argument("DeepSeek-V4 shared FP8 requires an admitted pool owner");
        return {SharedFP8PreparedPlanes::bind(gateUp, down), std::move(pool)};
    }
};
}
