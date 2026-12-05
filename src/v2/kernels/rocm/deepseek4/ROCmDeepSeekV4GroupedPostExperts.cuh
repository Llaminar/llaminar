/**
 * @file ROCmDeepSeekV4GroupedPostExperts.cuh
 * @brief Participant-local compact HIP expert wave for the counted DeepSeek-V4 layer.
 *
 * The route planner's count/offset and original-slot mapping remain the sole
 * ownership authority. This wave compacts live expert tiles, not tensor
 * inputs: Gate/Up reads the original token's one K32 row, and Down retains
 * the actual compact route extent and the original ordered weight publication.
 */
#pragma once

#include "kernels/rocm/gemm/ROCmResidentGroupedExpertTiles.cuh"
#include <hip/hip_cooperative_groups.h>

namespace llaminar2::deepseek4::rocm::post_attention
{
    namespace expert = ::llaminar2::rocm::moe;
    namespace directory = ::llaminar2::moe_grouped_directory;

    /** @brief Appended logical extent of the original directory bank, overwritten on every replay. */
    struct LiveExpertDirectory
    {
        std::uint32_t *tiles;
        unsigned *extent;
        unsigned capacity; ///< Admission only: inactive suffix is neither cleared nor read.
    };

    /** @brief Borrow the original grouped backend views, without creating an alternate placement plan. */
    struct NativeGroupedPostExperts
    {
        expert::ResidentExpertGroups groups;
        LiveExpertDirectory live;
        expert::ResidentExpertGateUp gateUp;
        expert::ResidentExpertDown down;
    };

    /** @brief Exact compacted native routes and their original canonical output destination. */
    struct PreweightedExpertScatter
    {
        const int *originalToGrouped;
        const float *compactOutput;
        float *canonical;
        int topK, width;
    };

    /** @brief Exclusive scratch for the live directory and one physical projection tile. */
    union GroupedPostExpertsScratch
    {
        unsigned scan[expert::kResidentGroupedImmaThreads];
        expert::ResidentExpertIMMAScratch tile;
    };

    /** @return Rounded positive tile count or zero for an empty extent. */
    __device__ __host__ inline unsigned groupedTilesFor(unsigned elements, unsigned tile) noexcept
    { return elements / tile + (elements % tile != 0u); }

    /**
     * @brief Publish a stable positive-work directory from the original grouped plan.
     * @param g Admitted expert identities and exact grouped route counts/offsets.
     * @param out Existing device-only bank overwritten up to its live extent, including zero.
     * @param scan Scratch of the one control CTA in the surrounding resident kernel.
     */
    __device__ __forceinline__ void buildLiveExpertDirectory(const expert::ResidentExpertGroups &g,
        const LiveExpertDirectory &out, unsigned (&scan)[expert::kResidentGroupedImmaThreads])
    {
        expert::buildLiveExpertDirectory(g, out.tiles, out.extent, out.capacity, scan);
    }

    /**
     * @brief Pack the original hidden once for each row consumed by local NativeQuantised experts.
     * @param input Existing HC-normalized FP32 rows, with original positive width.
     * @param codes Existing aligned K32 storage. Inactive rows are not written.
     * @param scales Original per-K32 FP32 scale words, same live extent as codes.
     * @param rows Exact active request-row prefix of the caller.
     * @param width Original hidden byte-stride in FP32 words, divisible by K32.
     * @param inverse Local original-slot-to-grouped mapping; negative slots are not local.
     * @param topK Exact original router-slot width.
     * @param sharedReadsAll True only when the original shared native expert needs every live row.
     */
    __device__ __forceinline__ void packResidentExpertHidden(const float *input, std::int8_t *codes, float *scales,
        unsigned rows, unsigned width, const int *inverse, unsigned topK, bool sharedReadsAll)
    {
        constexpr unsigned warps = expert::kResidentGroupedImmaThreads / 32u;
        const auto lane = threadIdx.x & 31u;
        const auto packets = width / 32u;
        for (auto row = blockIdx.x; row < rows; row += gridDim.x)
        {
            bool needed = sharedReadsAll;
            if (lane < topK && !needed) needed = inverse[static_cast<std::size_t>(row) * topK + lane] >= 0;
            if (!(__ballot_sync(0xffffffffffffffffull, needed) != 0u)) continue;
            for (auto chunk = threadIdx.x >> 5u; chunk < packets; chunk += warps)
            {
                const auto packet = static_cast<std::size_t>(row) * packets + chunk;
                expert::publishResidentExpertK32(input[packet * 32u + lane], codes + packet * 32u, scales + packet,
                    static_cast<int>(lane));
            }
        }
    }

    /**
     * @brief Execute precisely the positive Gate/Up and Down tiles after local grouping and K32 packing.
     * @param a Original prepared projection and live directory owner.
     * @param scratch This CTA's exclusive storage throughout both tile roles.
     * @param grid The enclosing post phase's whole-grid synchronization scope.
     */
    __device__ __forceinline__ void publishNativeGroupedPostExperts(const NativeGroupedPostExperts &a,
        GroupedPostExpertsScratch &scratch, cooperative_groups::grid_group grid)
    {
        if (blockIdx.x == 0u) buildLiveExpertDirectory(a.groups, a.live, scratch.scan);
        grid.sync(); // Every tile index is now a valid live publication, or the wave has no projection work.
        const auto tiles = *a.live.extent;
        const auto gateCols = groupedTilesFor(static_cast<unsigned>(a.gateUp.columns),
            expert::kResidentGroupedGateUpColumns);
        #pragma unroll 1
        for (std::size_t i = blockIdx.x; i < static_cast<std::size_t>(tiles) * gateCols; i += gridDim.x)
            expert::publishResidentExpertGateUp(a.gateUp, a.groups, static_cast<unsigned>(i / gateCols),
                static_cast<unsigned>(i % gateCols), scratch.tile);
        grid.sync(); // Retire all K32 producers before any Down role consumes them.
        const auto downCols = groupedTilesFor(static_cast<unsigned>(a.down.columns),
            expert::kResidentGroupedDownColumns);
        #pragma unroll 1
        for (std::size_t i = blockIdx.x; i < static_cast<std::size_t>(tiles) * downCols; i += gridDim.x)
            expert::publishResidentExpertDown(a.down, a.groups, static_cast<unsigned>(i / downCols),
                static_cast<unsigned>(i % downCols), scratch.tile);
        grid.sync();
    }

    /**
     * @brief Preserve original zero publication of CPU slots before any return materializer can overwrite them.
     * @param a Original inverse route mapping and compact/canonical banks.
     * @param rows Exact live prefix. No suffix of any bank is read or written.
     * @param grid Orders the returned CPU overwrite and original canonical fold.
     */
    __attribute__((noinline)) __device__ void scatterNativeLocalRoutes(const PreweightedExpertScatter &a,
        unsigned rows, cooperative_groups::grid_group grid)
    {
        const auto routes = static_cast<std::size_t>(rows) * a.topK;
        const auto extent = routes * a.width;
        const auto first = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        for (auto i = first; i < extent; i += static_cast<std::size_t>(gridDim.x) * blockDim.x)
        {
            const auto route = i / a.width, column = i % a.width;
            const int group = a.originalToGrouped[route];
            if (group < -1 || (group >= 0 && static_cast<std::size_t>(group) >= routes)) __builtin_trap();
            a.canonical[i] = group < 0 ? 0.0f : a.compactOutput[static_cast<std::size_t>(group) * a.width + column];
        }
        grid.sync();
    }
} // namespace llaminar2::deepseek4::rocm::post_attention
