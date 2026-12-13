/**
 * @file CUDADeepSeekV4GroupedPostExperts.cuh
 * @brief Participant-local compact CUDA expert wave for the counted DeepSeek-V4 layer.
 *
 * The route planner's count/offset and original-slot mapping remain the sole
 * ownership authority. This wave compacts live expert tiles, not tensor
 * inputs: Gate/Up reads the original token's one K32 row, and Down retains
 * the actual compact route extent and the original ordered weight publication.
 */
#pragma once

#include "kernels/cuda/gemm/CUDAResidentGroupedExpertTiles.cuh"
#include "kernels/cuda/gemm/CUDAResidentRoutedImmaMXFP4Wide.cuh"
#include "kernels/cuda/moe/CUDAExpertQ8Activation.cuh"
#include <cooperative_groups.h>

namespace llaminar2::deepseek4::cuda::post_attention
{
    namespace expert = ::llaminar2::cuda::moe;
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
     * @details Each integer count owns one interval and experts retain the
     * original descriptor order in this ascending form (also used by draft).
     * The Hopper prefill heavy-first form below emits the same intervals.
     * Neither scans sentinel tails nor clears capacity.
     */
    template<unsigned TileRows = expert::kGroupedImmaTileRows>
    __device__ __forceinline__ void buildLiveExpertDirectory(const expert::ResidentExpertGroups &g,
        const LiveExpertDirectory &out, unsigned (&scan)[expert::kResidentGroupedImmaThreads])
    {
        constexpr unsigned threads = expert::kResidentGroupedImmaThreads;
        unsigned base = 0u;
        for (auto first = 0u; first < static_cast<unsigned>(g.experts); first += threads)
        {
            const auto tid = threadIdx.x;
            const auto expertID = first + tid;
            const int count = expertID < static_cast<unsigned>(g.experts) ? g.counts[expertID] : 0;
            if (count < 0 || count > g.slots) __trap();
            const auto n = groupedTilesFor(static_cast<unsigned>(count), TileRows);
            scan[tid] = n;
            __syncthreads();
            for (unsigned stride = 1u; stride < threads; stride <<= 1u)
            {
                const auto addend = tid < stride ? 0u : scan[tid - stride];
                __syncthreads();
                scan[tid] += addend;
                __syncthreads();
            }
            const auto batch = scan[threads - 1u];
            if (batch > out.capacity - base) __trap();
            const auto offset = base + scan[tid] - n;
            for (auto tile = 0u; tile < n; ++tile)
            {
                const auto row = tile * TileRows;
                if (row >= directory::kMaximumRows) __trap();
                out.tiles[offset + tile] = (row << directory::kExpertBits) | expertID;
            }
            base += batch;
            __syncthreads(); // All lanes consumed this exact scan before a new expert batch may reuse it.
        }
        if (threadIdx.x == 0u) *out.extent = base;
    }

    /**
     * @brief Emit adjacent same-expert row pairs, then heavy-first singletons.
     * @details The first pass emits an even prefix in expert and row order.
     * An expert with an odd ticket count contributes only its last ticket
     * to the descending M16 buckets. Each scan still owns disjoint slots;
     * no extra directory storage or cross-CTA synchronization is needed.
     */
    template<unsigned TileRows>
    __device__ __forceinline__ void buildHeavyFirstExpertDirectory(const expert::ResidentExpertGroups &g,
        const LiveExpertDirectory &out, unsigned (&scan)[expert::kResidentGroupedImmaThreads])
    {
        constexpr unsigned threads = expert::kResidentGroupedImmaThreads;
        unsigned base = 0u;
        static_assert((TileRows >= 16u && TileRows % 16u == 0u));
        constexpr unsigned pairBucket = TileRows / 16u + 1u;
        for (unsigned bucket = pairBucket; bucket; --bucket)
        for (auto first = 0u; first < static_cast<unsigned>(g.experts); first += threads)
        {
            const auto tid = threadIdx.x;
            const auto expertID = first + tid;
            const int count = expertID < static_cast<unsigned>(g.experts) ? g.counts[expertID] : 0;
            if (count < 0 || count > g.slots) __trap();
            const unsigned tiles = groupedTilesFor(static_cast<unsigned>(count), TileRows);
            const unsigned paired = tiles & ~1u;
            const unsigned remaining = (tiles & 1u) ? static_cast<unsigned>(count) - paired * TileRows : 0u;
            const unsigned n = bucket == pairBucket ? paired : unsigned(groupedTilesFor(remaining, 16u) == bucket);
            scan[tid] = n;
            __syncthreads();
            for (unsigned stride = 1u; stride < threads; stride <<= 1u)
            {
                const auto addend = tid < stride ? 0u : scan[tid - stride];
                __syncthreads();
                scan[tid] += addend;
                __syncthreads();
            }
            const auto batch = scan[threads - 1u];
            if (batch > out.capacity - base) __trap();
            const auto offset = base + scan[tid] - n;
            for (auto tile = 0u; tile < n; ++tile)
            {
                const auto row = (bucket == pairBucket ? tile : paired) * TileRows;
                if (row >= directory::kMaximumRows) __trap();
                out.tiles[offset + tile] = (row << directory::kExpertBits) | expertID;
            }
            base += batch;
            __syncthreads(); // All lanes consumed this exact scan before a new expert batch may reuse it.
        }
        if (threadIdx.x == 0u) *out.extent = base;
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
            if (!__any_sync(0xffffffffu, needed)) continue;
            // Load the next independent K32 stripe before reducing this
            // one. Each stripe keeps the same warp lanes and scale tree.
            const auto rowBase = static_cast<std::size_t>(row) * packets;
            auto chunk = threadIdx.x >> 5u;
            for (; chunk + warps < packets; chunk += 2u * warps)
            {
                const auto first = rowBase + chunk;
                const auto next = first + warps;
                const float v0 = input[first * 32u + lane];
                const float v1 = input[next * 32u + lane];
                expert::publishExpertK32(v0, codes + first * 32u, scales + first, lane);
                expert::publishExpertK32(v1, codes + next * 32u, scales + next, lane);
            }
            if (chunk < packets)
            {
                const auto packet = rowBase + chunk;
                expert::publishExpertK32(input[packet * 32u + lane], codes + packet * 32u, scales + packet, lane);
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
        const auto gateCols = groupedTilesFor(a.gateUp.columns, expert::kResidentGroupedGateUpColumns);
        for (std::size_t i = blockIdx.x; i < static_cast<std::size_t>(tiles) * gateCols; i += gridDim.x)
            expert::publishResidentExpertGateUp(a.gateUp, a.groups, static_cast<unsigned>(i / gateCols),
                static_cast<unsigned>(i % gateCols), scratch.tile);
        grid.sync(); // Retire all K32 producers before any Down role consumes them.
        const auto downCols = groupedTilesFor(a.down.columns, expert::kResidentGroupedDownColumns);
        for (std::size_t i = blockIdx.x; i < static_cast<std::size_t>(tiles) * downCols; i += gridDim.x)
            expert::publishResidentExpertDown(a.down, a.groups, static_cast<unsigned>(i / downCols),
                static_cast<unsigned>(i % downCols), scratch.tile);
        grid.sync();
    }

    /**
     * @brief Publish full-width routed prefill using two independent tile teams per CTA.
     * @details Directory entries describe positive target-sized expert intervals; a tail
     * issues only its live m16 groups. The compact directory bank belongs to the
     * existing arena and its 16-row capacity safely bounds all wider tickets.
     * Named team barriers are private to the phase. The enclosing grid joins on
     * return, regardless of how many positive tickets each team owns.
     */
    template<bool PairedShared>
    __device__ __forceinline__ void publishNativeRoutedImma(const NativeGroupedPostExperts &a,
        unsigned (&scratch)[expert::kResidentGroupedImmaThreads], cooperative_groups::grid_group grid)
    {
        using G=expert::ResidentRoutedImmaGeometry;
        constexpr auto geometry=G::compiled();
        static_assert(G::teams*G::teamThreads==expert::kResidentGroupedImmaThreads);
        // Only the measured compiled Hopper geometry uses four M16 subtiles
        // per 64-row ticket. Other geometries retain ascending ownership.
        constexpr bool balance = geometry.rowCapacity == 64u;
        if (blockIdx.x == 0u)
        {
            if constexpr (balance)
                buildHeavyFirstExpertDirectory<geometry.rowCapacity>(a.groups, a.live, scratch);
            else
                buildLiveExpertDirectory<geometry.rowCapacity>(a.groups, a.live, scratch);
        }
        grid.sync();
        const auto tickets=*a.live.extent;
        const unsigned team=threadIdx.x/G::teamThreads;
        const auto first=static_cast<std::size_t>(blockIdx.x)*G::teams+team;
        const auto step=static_cast<std::size_t>(gridDim.x)*G::teams;
        // Heavy-first ordering plus serpentine ownership spreads the heavier
        // front of successive waves across opposite ends of the team grid.
        // Reverse only live tickets, including the ragged last wave. Operands,
        // output addresses and per-row fold order remain fixed.
        const auto ticket=[&](std::size_t linear,unsigned columns,unsigned stripe) {
            if constexpr (balance)
            {
                const auto wave = linear / step;
                if (wave & 1u)
                {
                    const auto base = wave * step;
                    const auto remaining = static_cast<std::size_t>(tickets) * columns - base;
                    const auto width = remaining < step ? remaining : step;
                    linear = base + (width - 1u - (linear - base));
                }
            }
            // Interleave equal stripes of adjacent row tickets so both teams
            // can reuse cached weights. Each team retains its own ring and
            // barriers. An unpaired final ticket keeps ascending stripes.
            if constexpr (balance)
            {
                if (linear < static_cast<std::size_t>(tickets & ~1u) * columns)
                {
                    const auto task = linear / 2u;
                    linear = (2u * (task / columns) + (linear & 1u)) * columns + task % columns;
                }
            }
            const auto word=a.groups.directory[linear/columns];
            const unsigned ex=word&directory::kExpertMask;
            const int row=static_cast<int>(word>>directory::kExpertBits);
            if(word==UINT32_MAX || ex>=unsigned(a.groups.experts)) __trap();
            const int offset=a.groups.offsets[ex], count=a.groups.counts[ex];
            if(row>=count || offset<0 || count>a.groups.slots || offset>a.groups.slots-count) __trap();
            return expert::ResidentRoutedImmaTicket{int(ex),offset+row,min(int(geometry.rowCapacity),count-row),int(linear%columns*stripe)};
        };
        namespace wide = ::llaminar2::cuda::moe::wide_routed_mxfp4;
        constexpr bool supportsWide = geometry.rowCapacity == wide::kWideRows;
        constexpr auto mx = kNativeQuantisedMXFP4Codebook;
        // A wide ticket is two adjacent positive column stripes. A hot
        // MXFP4 expert reuses one packed ring across the whole ticket. Other
        // codebooks in that same shape use the canonical stripe bodies,
        // including the last positive partial stripe. Other shapes and SMs
        // retain their original ticket geometry and all-format implementation.
        {
            constexpr unsigned base = geometry.projectionColumns;
            const bool paired = supportsWide && a.gateUp.reduction == wide::kGateReduction &&
                a.gateUp.parts == wide::kPartCount;
            const unsigned stripe = paired ? 2 * base : base;
            const auto columns = groupedTilesFor(a.gateUp.columns, stripe);
            for (auto i = first; i < static_cast<std::size_t>(tickets) * columns; i += step)
            {
                auto t = ticket(i, columns, stripe);
                if constexpr (supportsWide)
                {
                    if (paired && a.gateUp.gate[t.expert].codebook_id == mx && a.gateUp.up[t.expert].codebook_id == mx)
                    {
                        wide::projectWideMXFP4<true, PairedShared>(a.gateUp, t, team);
                        continue;
                    }
                }
                expert::publishResidentRoutedImmaGateUp(a.gateUp, t, team);
                if (paired)
                {
                    t.column += base;
                    if (t.column < a.gateUp.columns) expert::publishResidentRoutedImmaGateUp(a.gateUp, t, team);
                }
            }
        }
        grid.sync(); // all positive SwiGLU Q8 producer tickets retire before Down
        {
            constexpr unsigned base = 2 * geometry.projectionColumns;
            const bool paired = supportsWide && a.down.reduction == wide::kDownReduction && a.down.parts == wide::kPartCount;
            const unsigned stripe = paired ? 2 * base : base;
            const auto columns = groupedTilesFor(a.down.columns, stripe);
            for (auto i = first; i < static_cast<std::size_t>(tickets) * columns; i += step)
            {
                auto t = ticket(i, columns, stripe);
                if constexpr (supportsWide)
                {
                    if (paired && a.down.down[t.expert].codebook_id == mx)
                    {
                        wide::projectWideMXFP4<false, PairedShared>(a.down, t, team);
                        continue;
                    }
                }
                expert::publishResidentRoutedImmaDown(a.down, t, team);
                if (paired)
                {
                    t.column += base;
                    if (t.column < a.down.columns) expert::publishResidentRoutedImmaDown(a.down, t, team);
                }
            }
        }
        grid.sync(); // both teams retire before other post phases reuse CTA resources
    }

    /**
     * @brief Preserve original zero publication of CPU slots before any return materializer can overwrite them.
     * @param a Original inverse route mapping and compact/canonical banks.
     * @param rows Exact live prefix. No suffix of any bank is read or written.
     * @param grid Orders the returned CPU overwrite and original canonical fold.
     */
    __device__ __forceinline__ void scatterNativeLocalRoutes(const PreweightedExpertScatter &a,
        unsigned rows, cooperative_groups::grid_group grid)
    {
        const auto routes = static_cast<std::size_t>(rows) * a.topK;
        const auto extent = routes * a.width;
        const auto first = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        for (auto i = first; i < extent; i += static_cast<std::size_t>(gridDim.x) * blockDim.x)
        {
            const auto route = i / a.width, column = i % a.width;
            const int group = a.originalToGrouped[route];
            if (group < -1 || (group >= 0 && static_cast<std::size_t>(group) >= routes)) __trap();
            a.canonical[i] = group < 0 ? 0.0f : a.compactOutput[static_cast<std::size_t>(group) * a.width + column];
        }
        grid.sync();
    }
} // namespace llaminar2::deepseek4::cuda::post_attention
