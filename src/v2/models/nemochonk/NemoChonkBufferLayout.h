/**
 * @file NemoChonkBufferLayout.h
 * @brief Declarative arena buffer inventory and geometry resolver for NemoChonk.
 */
#pragma once

#include "NemoChonkMemoryGeometry.h"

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

    /** @return Verifier rows whose GDP state is kept; @p target_rows is zero without MTP. */
    [[nodiscard]] constexpr int nemoChonkSnapshotSlots(int target_rows) noexcept
    {
        return target_rows <= 0 ? 1 : target_rows < 2 ? 2 : target_rows > 16 ? 16 : target_rows;
    }
    /** @brief Return exact GDP verifier snapshot slot count matching retained MTP graph capacity. */
    [[nodiscard]] inline int nemoChonkGDPSnapshotSlots(const MTPRuntimeConfig &mtp) noexcept
    {
        return nemoChonkSnapshotSlots(retainsMTPGraphCapacity(mtp) ? resolveMTPRetainedTargetQueryRows(mtp) : 0);
    }

    /** @brief Return the canonical NemoChonk arena buffer declarations. */
    std::span<const NemoChonkBufferDeclaration> nemoChonkBufferDeclarations();

    /** @brief Extend a base GraphSchema with NemoChonk wide-res, GDP/MQA/DSA state, and overlaid scratch. */
    void applyNemoChonkBufferLayout(GraphSchema &schema);

    /** @brief The dimensions of one participant's arena. */
    struct NemoChonkBufferDimensions
    {
        int shards = 1;         ///< Tensor-parallel degree.
        int context_tokens = 0; ///< Tokens of the per-request banks.
        int rows = 0;           ///< Rows of one forward.
        int gdp_layers = 0, mqa_layers = 0; ///< Main layers of this participant.
        int snapshot_slots = 1; ///< Verifier rows whose GDP state is kept.
        bool paged_state = false; ///< Requests keep their state in serving pages and seats: the banks stay empty.
    };

    /** @brief Populate custom formulas and BufferId mappings from planning geometry. */
    void applyNemoChonkBufferGeometry(GraphResolverConfig &resolver, const NemoChonkMemoryGeometry &model,
                                      const NemoChonkBufferDimensions &dimensions);
    /** @brief The same for a participant graph. */
    void applyNemoChonkBufferGeometry(GraphResolverConfig &resolver, const GraphConfig &model, int max_rows);

} // namespace llaminar2
