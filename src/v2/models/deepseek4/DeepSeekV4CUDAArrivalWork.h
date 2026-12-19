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

    /**
     * @brief Dense TP splits local projection from the post-sum resident FFN and retains terminal HC.
     * @param phase Original captured forward phase.
     * @param layers Main-model layer roster size.
     * @param selectedLayers Layers with independent native CSA shortlist owners.
     * @param embedding Whether this full capture includes HC embedding expansion.
     * @param head Whether this full capture includes the counted HC terminal read.
     * @return Number of DeepSeek-specific work definitions; overlay collectives retain their own quote.
     */
    [[nodiscard]] constexpr std::size_t denseTPCUDAArrivalSites(CUDAArrivalPhase phase,
        std::size_t layers, std::size_t selectedLayers, bool embedding, bool head)
    {
        const auto resident = residentCUDAArrivalSites(phase, layers, selectedLayers);
        if (phase == CUDAArrivalPhase::FixedDecodePosition) return resident;
        // The projection takes raw-ring work from attention, keeping the
        // layer's handle count. The intermediate FFN HC writes are part of
        // following ingress programs; the last reduced FFN owns its own write.
        const auto endpoints = 1u + std::size_t(embedding) + std::size_t(head);
        if (resident > std::numeric_limits<std::size_t>::max() - endpoints)
            throw std::overflow_error("DeepSeek-V4 dense TP arrival-site count overflows size_t");
        return resident + endpoints;
    }
}
