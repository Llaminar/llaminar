/**
 * @file CUDADeepSeekV4PrefillRouteFold.cuh
 * @brief Warp-tiled terminal fold for resident, compact preweighted routes.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace llaminar2::deepseek4::cuda::post_attention::prefill_fold
{
    inline constexpr unsigned kLanes = 32, kColumnsPerLane = 4, kColumns = kLanes * kColumnsPerLane;

    /** @brief Load only the owned contiguous columns; vector instructions require actual pointer alignment. */
    __device__ __forceinline__ float4 load(const float *p, unsigned live)
    {
        if (live == kColumnsPerLane && !(reinterpret_cast<std::uintptr_t>(p) & 15u))
        {
            float4 v;
            asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
            return v;
        }
        return {live > 0 ? p[0] : 0.0f, live > 1 ? p[1] : 0.0f,
            live > 2 ? p[2] : 0.0f, live > 3 ? p[3] : 0.0f};
    }

    /** @brief Publish the original live word extent, without crossing or padding a row. */
    __device__ __forceinline__ void store(float *p, unsigned live, float4 v)
    {
        if (live == kColumnsPerLane && !(reinterpret_cast<std::uintptr_t>(p) & 15u))
            asm volatile("st.global.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
        else
        {
            if (live > 0) p[0] = v.x;
            if (live > 1) p[1] = v.y;
            if (live > 2) p[2] = v.z;
            if (live > 3) p[3] = v.w;
        }
    }

    /** @brief Identical original operand order and round-to-nearest additions, even for an absent slot. */
    __device__ __forceinline__ float addRN(float lhs, float rhs)
    {
        float sum;
        asm("add.rn.f32 %0,%1,%2;" : "=f"(sum) : "f"(lhs), "f"(rhs));
        return sum;
    }

    __device__ __forceinline__ float4 add(float4 lhs, float4 rhs)
    {
        return {addRN(lhs.x, rhs.x), addRN(lhs.y, rhs.y), addRN(lhs.z, rhs.z), addRN(lhs.w, rhs.w)};
    }

    /** @brief Publish both authoritative banks before optional per-column HC stores. */
    __device__ __forceinline__ float4 publishBanks(const float *shared, float *routed, float *combined,
        std::size_t offset, unsigned live, float4 sum)
    {
        store(routed + offset, live, sum);
        auto total = sum;
        if (shared)
        {
            // Unlike each routed add, the original combined store uses the
            // CUDA intrinsic and inherits the TU's FTZ policy. Keep its exact
            // operand order and rounding contract, including subnormal input.
            const auto v = load(shared + offset, live);
            total = {__fadd_rn(v.x, sum.x), __fadd_rn(v.y, sum.y), __fadd_rn(v.z, sum.z), __fadd_rn(v.w, sum.w)};
        }
        store(combined + offset, live, total);
        return total;
    }

    /**
     * @brief Each warp owns one live 128-column row tile; each lane owns up to four adjacent words.
     * @param publish Owner's original two-bank publication plus any terminal HC consumer materialization.
     * @pre Positive width/topK, topK at most 32, and complete warps in the resident grid.
     * @details A slot index is loaded/validated by just its own lane, then broadcast in original slot order.
     * Missing local routes contribute +0, not a skipped add. One route's values die before the next load.
     * The caller owns the original trailing grid join; no other participants are touched here.
     */
    template<class Publish>
    __device__ __forceinline__ void fold(const int *inverse, const float *compact, unsigned rows,
        unsigned width, unsigned topK, Publish publish)
    {
        const auto lane = threadIdx.x % kLanes;
        const auto first = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / kLanes;
        const auto stride = static_cast<std::size_t>(gridDim.x) * blockDim.x / kLanes;
        const auto tiles = width / kColumns + (width % kColumns != 0u);
        const auto work = static_cast<std::size_t>(rows) * tiles;
        const auto routeCapacity = static_cast<std::size_t>(rows) * topK;
        for (auto item = first; item < work; item += stride)
        {
            const auto row = item / tiles;
            const auto column = (item % tiles) * kColumns + lane * kColumnsPerLane;
            const unsigned live = column < width ? min(static_cast<unsigned>(width - column), kColumnsPerLane) : 0;
            const auto *const route = inverse + row * topK;
            const int own = lane < topK ? route[lane] : -1;
            if (own < -1 || (own >= 0 && static_cast<std::size_t>(own) >= routeCapacity)) __trap();
            // Issue each next load before consuming the current contribution.
            // Every slot, including an absent one, keeps its original add edge.
            const auto contribution = [&](unsigned k) {
                const int slot = __shfl_sync(0xffffffffu, own, k);
                return slot >= 0 && live
                    ? load(compact + static_cast<std::size_t>(slot) * width + column, live)
                    : float4{};
            };
            float4 sum{};
            auto current = contribution(0);
            for (unsigned k = 1; k < topK; ++k)
            {
                const auto next = contribution(k);
                sum = add(sum, current);
                current = next;
            }
            sum = add(sum, current);
            if (live) publish(row, column, row * width + column, live, sum);
        }
    }
} // namespace llaminar2::deepseek4::cuda::post_attention::prefill_fold
