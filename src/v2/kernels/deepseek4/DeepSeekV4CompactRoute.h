/**
 * @file DeepSeekV4CompactRoute.h
 * @brief One original route slot of the exact verifier: a local expert row, a CPU expert's slot, or corrupt state.
 *
 * The verifier kernel stops the device on corrupt state. With CPU experts a slot without a local group is ordinary, so
 * the two must never be confused. The rule is shared with host tests, which need no device.
 */
#pragma once

#if defined(__CUDACC__) || defined(__HIPCC__)
#define LLAMINAR_DSV4_ROUTE_HD __host__ __device__
#else
#define LLAMINAR_DSV4_ROUTE_HD
#endif

namespace llaminar2::deepseek4
{
/** @brief Where the expert of one live route slot is evaluated. */
enum class CompactRouteOwner : unsigned char
{
    Local,    ///< This participant evaluates the route in its grouped row.
    External, ///< A CPU expert owns the slot; the GPU neither reads nor evaluates it.
    Invalid,  ///< The grouping contradicts itself or names a foreign expert.
};

/**
 * @brief Classify one live route slot from both directions of the grouping.
 * @param slots Grouped row to original slot; read only for a group inside the live prefix.
 * @param group Grouped row of this slot, or -1 when the grouping assigned none.
 * @param slot Original route slot.
 * @param live Live route slots.
 * @param expert Routed expert.
 * @param experts Experts of the model.
 * @param external Whether the placement admits experts outside the GPUs.
 * @return Owner of the slot.
 */
[[nodiscard]] LLAMINAR_DSV4_ROUTE_HD constexpr CompactRouteOwner classifyCompactRoute(
    const int *slots, int group, unsigned slot, unsigned live, int expert, int experts, bool external)
{
    if (expert < 0 || expert >= experts) return CompactRouteOwner::Invalid;
    if (group == -1) return external ? CompactRouteOwner::External : CompactRouteOwner::Invalid;
    if (group < 0 || static_cast<unsigned>(group) >= live || slots[group] != static_cast<int>(slot))
        return CompactRouteOwner::Invalid;
    return CompactRouteOwner::Local;
}
} // namespace llaminar2::deepseek4

#undef LLAMINAR_DSV4_ROUTE_HD
