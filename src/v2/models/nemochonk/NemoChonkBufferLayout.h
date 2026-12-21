/**
 * @file NemoChonkBufferLayout.h
 * @brief Declarative arena buffer inventory and geometry resolver for NemoChonk.
 */
#pragma once

#include "../../execution/local_execution/graph/GraphSchema.h"
#include "../../execution/local_execution/graph/GraphResolver.h"
#include "../../memory/BufferId.h"
#include "../GraphTypes.h"

#include <cstddef>
#include <span>

namespace llaminar2
{
    struct NemoChonkBufferDeclaration
    {
        BufferId id;
        BufferSpec spec;
    };

    /** @brief Return exact GDP verifier snapshot slot count matching retained MTP graph capacity. */
    [[nodiscard]] inline int nemoChonkGDPSnapshotSlots(const MTPRuntimeConfig &mtp) noexcept
    {
        if (!retainsMTPGraphCapacity(mtp))
            return 1;
        const int rows = resolveMTPRetainedTargetQueryRows(mtp);
        return rows < 2 ? 2 : (rows > 16 ? 16 : rows);
    }

    /** @brief Return the canonical NemoChonk arena buffer declarations. */
    std::span<const NemoChonkBufferDeclaration> nemoChonkBufferDeclarations();

    /** @brief Extend a base GraphSchema with NemoChonk wide-res, GDP/MQA/DSA state, and overlaid scratch. */
    void applyNemoChonkBufferLayout(GraphSchema &schema, const GraphConfig &model);

    /** @brief Populate GraphResolverConfig custom formulas and BufferId mappings for NemoChonk. */
    void applyNemoChonkBufferGeometry(GraphResolverConfig &resolver, const GraphConfig &model, int max_rows);

    /** @brief Compute total persistent GDP/MQA/DSA state + overlaid scratch bytes for capacity planning. */
    std::size_t estimateNemoChonkArenaBytes(const NemoChonkConfig &cfg, int tp_size, int max_seq_len, int max_rows, bool has_mtp);

} // namespace llaminar2
