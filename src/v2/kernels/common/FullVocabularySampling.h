/** @file FullVocabularySampling.h
 * @brief Operands of one draw from a complete vocabulary row (temperature and nucleus, no top-k).
 */
#pragma once
#include <cmath>
#include <cstdint>

namespace llaminar2
{
struct MTPGreedyPenaltyPolicy;

/** @brief Resident operands. The logits are read only; penalties apply while loading. */
struct FullVocabularySampleArgs
{
    const float *logits = nullptr;
    int vocab = 0;
    float temperature = 1.f, topP = 1.f;
    const std::uint64_t *seed = nullptr;   ///< Admitted request seed.
    const std::int32_t *position = nullptr; ///< Resident frontier; the draw belongs to position + offset.
    int positionOffset = 0;
    const std::int32_t *penaltyCounts = nullptr; ///< Generated-token counts, bound together with the policy or not at all.
    const MTPGreedyPenaltyPolicy *penaltyPolicy = nullptr;
    std::int32_t *token = nullptr;

    /** @return Whether the operands are complete and the law is defined. */
    [[nodiscard]] bool valid() const noexcept
    {
        return logits && vocab > 0 && std::isfinite(temperature) && temperature > 0.f && topP > 0.f && topP <= 1.f && seed && position && token &&
            !penaltyCounts == !penaltyPolicy;
    }
};
}
