/**
 * @file DeepSeekV4CUDAArrivalWork.h
 * @brief Physical mutable-work definitions of the resident ordinary CUDA layer.
 *
 * A handle names one independently selected work definition, not a selector or
 * actual body visit. Both device-only and colocated CPU post cuts use the same
 * two compute phases and attention roles. A CPU ticket needs no CUDA mutable
 * handle when carried inside the resident post grid. Admission and lowering
 * share these counts; native graph validation remains the final authority.
 */
#pragma once

#include <cstddef>
#include <limits>
#include <stdexcept>

namespace llaminar2::deepseek4
{
    /** @brief The counted chunk owner differs from the original position-owned M1 row. */
    enum class CUDAArrivalPhase { CountedPrefill, FixedDecodePosition };

    /** @brief Only counted CSA owns a separate scored shortlist definition. */
    enum class CUDAArrivalAttention { WindowOrExhaustive, Selected };

    /** @return Mutable cooperative ingress definitions (decode uses a cold exact fixed grid). */
    [[nodiscard]] constexpr std::size_t ingressCUDAArrivalSites(CUDAArrivalPhase phase) noexcept
    { return phase == CUDAArrivalPhase::CountedPrefill ? 1u : 0u; }

    /** @return Mutable prefill sparse/raw/shortlist work, or one resident fixed-decode attention definition. */
    [[nodiscard]] constexpr std::size_t nativeAttentionCUDAArrivalSites(CUDAArrivalPhase phase,
        CUDAArrivalAttention attention) noexcept
    {
        if (phase == CUDAArrivalPhase::FixedDecodePosition) return 1u;
        return 2u + (attention == CUDAArrivalAttention::Selected ? 1u : 0u);
    }

    /** @return Mutable cooperative post definitions (decode uses a cold exact fixed grid). */
    [[nodiscard]] constexpr std::size_t postCUDAArrivalSites(CUDAArrivalPhase phase) noexcept
    { return phase == CUDAArrivalPhase::CountedPrefill ? 1u : 0u; }

    /**
     * @brief Price handles for one retained parent, indexed by its own admitted layer roster.
     * @param phase Original ordinary owner phase, never inferred from row capacity.
     * @param layers Main-model layer count of this parent.
     * @param selectedLayers Subset with a real independent CSA shortlist.
     * @return Exact total mutable work definitions (ordinary/disabled definitions are counted separately for graph policy).
     */
    [[nodiscard]] constexpr std::size_t residentCUDAArrivalSites(CUDAArrivalPhase phase,
        std::size_t layers, std::size_t selectedLayers)
    {
        if (phase != CUDAArrivalPhase::CountedPrefill && phase != CUDAArrivalPhase::FixedDecodePosition)
            throw std::invalid_argument("DeepSeek-V4 native CUDA arrival has an unknown phase");
        if (!layers || selectedLayers > layers)
            throw std::invalid_argument("DeepSeek-V4 native CUDA arrival needs a complete selected-layer subset");
        const auto base = ingressCUDAArrivalSites(phase) +
            nativeAttentionCUDAArrivalSites(phase, CUDAArrivalAttention::WindowOrExhaustive) + postCUDAArrivalSites(phase);
        const auto extra = phase == CUDAArrivalPhase::CountedPrefill ? selectedLayers : 0u;
        if (layers > (std::numeric_limits<std::size_t>::max() - extra) / base)
            throw std::overflow_error("DeepSeek-V4 native CUDA arrival owner handle count overflows size_t");
        return layers * base + extra;
    }

    /** @brief Exactly one counted slot-transfer definition per mapped layer
     * on each GPU: root return and peer publication are mutually exclusive. */
    enum class CUDARouteTransfer { DeviceOnly, MappedCohort };

    /**
     * @brief Dense TP splits local projection from the post-sum resident FFN and retains terminal HC.
     * @param phase Original captured forward phase.
     * @param layers Main-model layer roster size.
     * @param selectedLayers Layers with independent native CSA shortlist owners.
     * @param embedding Whether this full capture includes HC embedding expansion.
     * @param transfer Whether the original routed tiers own the sparse CUDA slot collective.
     * @return Number of DeepSeek-specific work definitions; other overlay collectives retain their own quote.
     */
    [[nodiscard]] constexpr std::size_t denseTPCUDAArrivalSites(CUDAArrivalPhase phase,
        std::size_t layers, std::size_t selectedLayers, bool embedding,
        CUDARouteTransfer transfer = CUDARouteTransfer::DeviceOnly)
    {
        const auto resident = residentCUDAArrivalSites(phase, layers, selectedLayers);
        // Both dense TP pre-sums size their grid from compulsory projection
        // work. The exact position only changes loops inside that grid, never
        // a graph node. Standalone sparse attention still needs its selector.
        if (phase == CUDAArrivalPhase::FixedDecodePosition) return 0u;
        // The projection takes raw-ring work from attention, keeping the
        // layer's handle count. The intermediate FFN HC writes are part of
        // following ingress programs. The last FFN has exactly one counted
        // publication, either the head ingress or a headless trunk write.
        const auto endpoints = 1u + std::size_t(embedding) +
            (transfer == CUDARouteTransfer::MappedCohort ? layers : 0u);
        if (resident > std::numeric_limits<std::size_t>::max() - endpoints)
            throw std::overflow_error("DeepSeek-V4 dense TP arrival-site count overflows size_t");
        return resident + endpoints;
    }
}
