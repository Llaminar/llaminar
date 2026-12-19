/**
 * @file CUDANativeQuantisedResidentBK64.cuh
 * @brief Device-local tiling and physically sharded tensor arithmetic in one CUDA resident grid.
 *
 * The scope of each device call is one live output tile. Every participating
 * CTA executes one complete native IMMA arithmetic leaf. Empty work belongs
 * to the enclosing capture controller and cannot enter this interface.
 */
#pragma once

#include "CUDANativeQuantisedResidentBK64.h"
#include "kernels/common/NativeEmbeddingIQTables.h"
#include <cuda_runtime.h>


namespace llaminar2::cuda::prefill
{
    /** @return Number of positive logical tiles without overflow from rounding the dimension. */
    [[nodiscard]] __host__ __device__ inline unsigned residentBK64Tiles(unsigned extent, unsigned block) noexcept
    { return extent / block + (extent % block != 0u); }

    /** @brief Cold-proven dense tile domain, selected from all original prepared projections. */
    enum class ResidentBK64TileDomain : std::uint8_t { AllCodebooks, Q8Only };
    inline constexpr std::uint8_t kResidentBK64Q8_0 = 19; ///< Exact Q8_0 execution codebook.

    /** @return Whether this original bound payload admits the direct 16-byte Q8 tensor copy. */
    [[nodiscard]] inline __host__ __device__ bool canUseResidentQ8Tile(const DeviceNativeQuantisedMatrixDesc &w) noexcept
    {
        return w.codebook_id == kResidentBK64Q8_0 && w.payload &&
            reinterpret_cast<std::uintptr_t>(w.payload) % 16u == 0u;
    }

    /** @brief Exclusive CTA-local scratch; all typed tile specializations must fit it. */
    struct alignas(16) ResidentBK64Scratch
    {
        unsigned char bytes[ResidentBK64Geometry::scratchBytes];
    };

#define LLAMINAR_RESIDENT_BK64_DEVICE_SYMBOL_(i) residentBK64TileShard##i
#define LLAMINAR_RESIDENT_BK64_DEVICE_SYMBOL(i) LLAMINAR_RESIDENT_BK64_DEVICE_SYMBOL_(i)
    /** @brief Original admitted K32 code and scale planes, read-only after publication. */
    struct ResidentDenseK32Bank
    {
        std::int8_t *codes;
        float *scales;
    };

    /** @brief Non-owning IQ grid addresses in the primary CUDA backend image. */
    struct BorrowedResidentBK64IQ
    {
        NativeEmbeddingIQTables view;
        template <std::uint8_t Codebook>
        __device__ __forceinline__ std::uint32_t iq3(int idx) const
        {
            if constexpr (Codebook == 11) return __ldg(view.iq3s + idx);
            else return view.iq3xxs[idx];
        }
        template <std::uint8_t Codebook>
        __device__ __forceinline__ std::uint64_t iq2(int idx) const
        {
            if constexpr (Codebook == 13) return __ldg(view.iq2s + idx);
            else if constexpr (Codebook == 14) return __ldg(view.iq2xs + idx);
            else return view.iq2xxs[idx];
        }
        __device__ __forceinline__ std::uint64_t iq1(int idx) const { return __ldg(view.iq1s + idx); }
    };

#define LLAMINAR_DECLARE_RESIDENT_BK64_DEVICE_SHARD(i)                                      \
    __device__ void LLAMINAR_RESIDENT_BK64_DEVICE_SYMBOL(i)(const ResidentBK64Projection &, \
        const std::int8_t *, const float *, int, unsigned, unsigned, ResidentBK64Scratch &); \
    __device__ void LLAMINAR_RESIDENT_BK64_DEVICE_SYMBOL(i)(const ResidentBK64Projection &, \
        const ResidentDenseK32Bank &, int, unsigned, unsigned, ResidentBK64Scratch &, const BorrowedResidentBK64IQ &)
    LLAMINAR_DECLARE_RESIDENT_BK64_DEVICE_SHARD(0);
    LLAMINAR_DECLARE_RESIDENT_BK64_DEVICE_SHARD(1);
    LLAMINAR_DECLARE_RESIDENT_BK64_DEVICE_SHARD(2);
    LLAMINAR_DECLARE_RESIDENT_BK64_DEVICE_SHARD(3);
    LLAMINAR_DECLARE_RESIDENT_BK64_DEVICE_SHARD(4);
    LLAMINAR_DECLARE_RESIDENT_BK64_DEVICE_SHARD(5);
    LLAMINAR_DECLARE_RESIDENT_BK64_DEVICE_SHARD(6);
    LLAMINAR_DECLARE_RESIDENT_BK64_DEVICE_SHARD(7);
#undef LLAMINAR_DECLARE_RESIDENT_BK64_DEVICE_SHARD

    /** @brief Exact Q8_0 leaf without callable register requirements from other codebooks. */
    __device__ void residentBK64Q8Tile(const ResidentBK64Projection &, const std::int8_t *, const float *,
                                      int, unsigned, unsigned, ResidentBK64Scratch &);

    /** @brief Route a CTA to exactly one physical codebook shard. */
    template<class... Args>
    __device__ __forceinline__ void dispatchResidentBK64Tile(const ResidentBK64Projection &projection, Args &&...args)
    {
        switch (projection.shard)
        {
#define LLAMINAR_RESIDENT_BK64_CASE(i)                                                      \
        case i: LLAMINAR_RESIDENT_BK64_DEVICE_SYMBOL(i)(projection, static_cast<Args &&>(args)...); break
        LLAMINAR_RESIDENT_BK64_CASE(0);
        LLAMINAR_RESIDENT_BK64_CASE(1);
        LLAMINAR_RESIDENT_BK64_CASE(2);
        LLAMINAR_RESIDENT_BK64_CASE(3);
        LLAMINAR_RESIDENT_BK64_CASE(4);
        LLAMINAR_RESIDENT_BK64_CASE(5);
        LLAMINAR_RESIDENT_BK64_CASE(6);
        LLAMINAR_RESIDENT_BK64_CASE(7);
#undef LLAMINAR_RESIDENT_BK64_CASE
        default: __trap();
        }
    }

    /**
     * @brief Execute precisely one original native prefill tile from a uniform CTA context.
     * @tparam Domain Immutable admitted set of codebooks for the surrounding compiled entry.
     * @param projection Cold validated prepared weight and output.
     * @param codes Original dense K32 rows published by the preceding grid barrier.
     * @param scales Original per-K32 FP32 scales from the same publication.
     * @param rows The original exact positive live rows; never allocation capacity.
     * @param rowTile Logical M tile in the live invocation, independent of CTA index.
     * @param columnTile Logical N tile in the original matrix.
     * @param scratch This CTA's exclusive shared-memory tile bank.
     */
    template<ResidentBK64TileDomain Domain = ResidentBK64TileDomain::AllCodebooks>
    __device__ __forceinline__ void publishResidentBK64Tile(const ResidentBK64Projection &projection,
        const std::int8_t *codes, const float *scales, int rows, unsigned rowTile, unsigned columnTile,
        ResidentBK64Scratch &scratch)
    {
        if constexpr (Domain == ResidentBK64TileDomain::Q8Only)
            residentBK64Q8Tile(projection, codes, scales, rows, rowTile, columnTile, scratch);
        else dispatchResidentBK64Tile(projection, codes, scales, rows, rowTile, columnTile, scratch);
        // Independent subsequent tile users can claim this same scratch only
        // after every lane is done, including partial-row output lanes.
        __syncthreads();
    }

    /** @brief Separately linked leaf: borrow both grid-constant views without stack arguments. */
    __device__ __forceinline__ void publishResidentBK64Tile(const ResidentBK64Projection &projection,
        const ResidentDenseK32Bank &bank, int rows, unsigned rowTile, unsigned columnTile,
        ResidentBK64Scratch &scratch, const BorrowedResidentBK64IQ &iq)
    {
        dispatchResidentBK64Tile(projection, bank, rows, rowTile, columnTile, scratch, iq);
        __syncthreads();
    }
}
