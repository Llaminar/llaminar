/**
 * @file CUDADSparkDraftInput.h
 * @brief Participant-local sealed native embedding and HC input publication.
 *
 * DSpark borrows the target's original embedding bytes, including immutable
 * IQ tables, while the draft's positions, IDs and trunk remain its own arena.
 * Publishing the three ordered values from the same immutable anchor/frontier
 * needs no temporary token readback, scratch projection, or extra graph nodes.
 */
#pragma once

#include "kernels/common/NativeEmbeddingDecode.h"
#include "kernels/common/NativeEmbeddingLayout.h"

#include <cstdint>

namespace llaminar2::deepseek4
{
    /** @brief Device-owned controller ingress and disjoint proposal-row publications. */
    struct DSparkBlockInputs
    {
        int blockRows = 0;                       ///< Exact noncausal width from the drafter manifest.
        int requests = 1;                        ///< Live concurrent requests drafted together (1 for single-request, 1..8 for serving).
        int contextLimit = 0;                    ///< Drafter coordinate limit, not the target's active request limit.
        int vocab = 0;                           ///< Whole original target vocabulary; no local remapping.
        std::int32_t noiseToken = -1;             ///< Manifest noise ID; positions after the anchor always use it.
        const std::int32_t *committedFrontier = nullptr; ///< Original device-owned committed coordinate.
        const std::int32_t *anchor = nullptr;     ///< Selected anchor as published by the device controller.
        std::int32_t *positions = nullptr;        ///< [blockRows] original absolute positions.
        std::int32_t *tokens = nullptr;           ///< [blockRows] anchor followed by noise.
    };

    /** @brief The embedding authority is either a borrowed floating table or original packed rows. */
    struct CUDADSparkDraftInput
    {
        DSparkBlockInputs inputs;
        int hidden = 0;                           ///< Original target embedding row width.
        int hc = 0;                               ///< Ordered HC branch count for the draft trunk.
        const void *embeddingSource = nullptr;    ///< Original immutable target table on this participant.
        TensorType sourceType = TensorType::FP32; ///< Source format, not a conversion or publication policy.
        NativeEmbeddingLayout packedLayout;       ///< Exact original row stride and span for quantized tables.
        NativeEmbeddingIQTables tables;           ///< Borrowed immutable codebooks for the source format.
        float *embedding = nullptr;               ///< Disjoint draft [blockRows, hidden] arena buffer.
        float *trunk = nullptr;                   ///< Disjoint draft [blockRows, hc, hidden] arena buffer.
    };

    /**
     * @brief Record one fixed-live participant-local embedding/HC publication.
     * @param binding Original immutable source and exact admitted controller and arena bindings.
     * @param exactStream Non-null preparation/recording stream of the owning participant.
     * @throws std::invalid_argument For inconsistent operands, layout or stream.
     * @throws std::runtime_error For failed CUDA launch admission.
     */
    void runCUDADSparkDraftInput(const CUDADSparkDraftInput &binding, void *exactStream);
}
