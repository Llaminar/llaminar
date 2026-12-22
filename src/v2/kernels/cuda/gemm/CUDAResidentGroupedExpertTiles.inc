/**
 * @file CUDAResidentGroupedExpertTiles.inc
 * @brief Linkable resident adapters for the original grouped expert tensor-core bodies.
 *
 * This file belongs to the standalone native grouped IMMA translation unit:
 * its private arithmetic is shared through the tile-body includes, without
 * exporting launchers or letting any live descriptor choose a new kernel.
 */
#include "CUDAResidentGroupedExpertTiles.cuh"

namespace llaminar2::cuda::moe
{
namespace
{
    /** @brief One authenticated expert fragment in the caller's compact grouped directory. */
    struct LiveGroupedImmaTile
    {
        int expert, count, groupOffset, firstRow;
    };

    /** @brief Decode and validate the device-owned positive tile, not a bucket coordinate. */
    __device__ __forceinline__ LiveGroupedImmaTile resolveLiveImmaTile(const ResidentExpertGroups &g, unsigned tile)
    {
        if (g.layout == ResidentExpertRows::ContiguousShared)
        {
            if (g.experts != 1 || g.slots <= 0 || tile > static_cast<unsigned>((g.slots - 1) / kGroupedImmaTileRows)) __trap();
            return {0, g.slots, 0, static_cast<int>(tile * kGroupedImmaTileRows)};
        }
        const auto word = g.directory[tile];
        const int expert = static_cast<int>(word & kExpertMask);
        const int first = static_cast<int>(word >> kExpertBits);
        if (word == kUnusedDirectoryEntry || expert >= g.experts) __trap();
        const int count = g.counts[expert], offset = g.offsets[expert];
        if (count <= 0 || first >= count || offset < 0 || count > g.slots || offset > g.slots - count) __trap();
        return {expert, count, offset, first};
    }

    /** @brief Run the original ascending K-partition tap on the given grouped Down columns. */
    template<uint8_t CodebookId>
    static __device__ __forceinline__ void executeResidentExpertDownTile(const ResidentExpertDown &a,
        const ResidentExpertGroups &g, unsigned tile, unsigned columnTile, ResidentExpertIMMAScratch &scratch)
    {
        const auto t = resolveLiveImmaTile(g, tile);
        const int expert = t.expert, count = t.count, group_offset = t.groupOffset, local_first_row = t.firstRow;
        constexpr int ColumnsPerBlock = kResidentGroupedDownColumns;
        using Geometry = GroupedImmaGeometry<ColumnsPerBlock>;
        static_assert(Geometry::projection_threads == kResidentGroupedImmaThreads);
        const int N = a.columns, K = a.reduction, k_partitions = a.parts;
        const auto *const descriptors = a.down;
        const auto *const A_int8 = a.swigluCodes;
        const auto *const scales_A = a.swigluScales;
        const auto *const route_weights = a.weights;
        auto *const output = a.output;
#define LLAMINAR_IMMA_COLUMN_TILE static_cast<int>(columnTile)
#define LLAMINAR_IMMA_DOWN_SUMS static_assert(!kStreamContributions); auto *streamed_sums = &scratch.unusedStreamedSum
#define LLAMINAR_IMMA_DOWN_DOTS auto *streamed_dots = &scratch.unusedStreamedDot
#define LLAMINAR_IMMA_RESIDENT_DOWN
#define LLAMINAR_IMMA_DIRECT_STAGE scratch.partitionStage
#define LLAMINAR_IMMA_DOWN_STORAGE static_assert(kOperandBytes / sizeof(uint32_t) + kStagedMetadataWords <= sizeof(scratch.storage) / sizeof(uint32_t)); auto *shared_storage = scratch.storage
#include "CUDAMoEGroupedDownTileBody.inc"
#undef LLAMINAR_IMMA_DOWN_STORAGE
#undef LLAMINAR_IMMA_RESIDENT_DOWN
#undef LLAMINAR_IMMA_DIRECT_STAGE
#undef LLAMINAR_IMMA_DOWN_DOTS
#undef LLAMINAR_IMMA_DOWN_SUMS
#undef LLAMINAR_IMMA_COLUMN_TILE
    }

    /** @brief Run disjoint original Gate/Up warp owners and the exact clamped K32 publication. */
    template<uint8_t CodebookId>
    static __device__ __forceinline__ void executeResidentExpertGateUpTile(const ResidentExpertGateUp &a,
        const ResidentExpertGroups &g, unsigned tile, unsigned columnTile, ResidentExpertIMMAScratch &scratch)
    {
        const auto t = resolveLiveImmaTile(g, tile);
        const int expert = t.expert, count = t.count, group_offset = t.groupOffset, local_first_row = t.firstRow;
        constexpr int ColumnsPerBlock = kResidentGroupedGateUpColumns;
        using Geometry = ParallelGateUpGeometry<ColumnsPerBlock>;
        static_assert(Geometry::gate_up_threads == kResidentGroupedImmaThreads);
        const int N = a.columns, K = a.reduction, k_partitions = a.parts;
        const auto *const gate_descriptors = a.gate;
        const auto *const up_descriptors = a.up;
        const auto *const A_int8 = a.hiddenCodes;
        const auto *const scales_A = a.hiddenScales;
        const auto &source_rows = a.sourceRows;
        auto *const swiglu_int8 = a.swigluCodes;
        auto *const swiglu_scales = a.swigluScales;
        const auto swiglu_limit = a.operandLimit;
#define LLAMINAR_IMMA_COLUMN_TILE static_cast<int>(columnTile)
#define LLAMINAR_IMMA_ORIGINAL_ROWS volatile int *original_rows = scratch.originalRows
#define LLAMINAR_IMMA_PARALLEL_STORAGE static_assert(Geometry::gate_up_shared_bytes <= sizeof(scratch.storage)); auto *shared_storage = scratch.storage
#define LLAMINAR_IMMA_BIND_PARALLEL_EPILOGUE scratch.gateUp = {swiglu_int8, swiglu_scales, LLAMINAR_IMMA_COLUMN_TILE, grouped_row_base, active_rows, N, swiglu_limit}
#define LLAMINAR_IMMA_DEFER_PARALLEL_EPILOGUE
#define LLAMINAR_IMMA_DIRECT_STAGE scratch.partitionStage
#include "CUDAMoEGroupedParallelGateUpTileBody.inc"
#undef LLAMINAR_IMMA_DIRECT_STAGE
#undef LLAMINAR_IMMA_DEFER_PARALLEL_EPILOGUE
#undef LLAMINAR_IMMA_BIND_PARALLEL_EPILOGUE
#undef LLAMINAR_IMMA_PARALLEL_STORAGE
#undef LLAMINAR_IMMA_ORIGINAL_ROWS
#undef LLAMINAR_IMMA_COLUMN_TILE
    }
} // namespace

// Non-template device symbols instantiate the arithmetic only in device
// context. In particular nvcc must not host-instantiate the metadata visitor
// with an implicit device-lambda type from a separately linked native leaf.
#define LLAMINAR_DEFINE_EXPERT_TILE(CB) \
    __device__ void LLAMINAR_RESIDENT_GATE_SYMBOL(CB)(const ResidentExpertGateUp &a, const ResidentExpertGroups &g, \
        unsigned tile, unsigned columns, ResidentExpertIMMAScratch &scratch) \
    { executeResidentExpertGateUpTile<CB>(a, g, tile, columns, scratch); } \
    __device__ void LLAMINAR_RESIDENT_DOWN_SYMBOL(CB)(const ResidentExpertDown &a, const ResidentExpertGroups &g, \
        unsigned tile, unsigned columns, ResidentExpertIMMAScratch &scratch) \
    { executeResidentExpertDownTile<CB>(a, g, tile, columns, scratch); }
    LLAMINAR_RESIDENT_EXPERT_FORMATS(LLAMINAR_DEFINE_EXPERT_TILE);
#undef LLAMINAR_DEFINE_EXPERT_TILE
#undef LLAMINAR_RESIDENT_EXPERT_FORMATS
} // namespace llaminar2::cuda::moe
