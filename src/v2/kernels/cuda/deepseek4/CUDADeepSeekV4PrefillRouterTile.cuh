/**
 * @file CUDADeepSeekV4PrefillRouterTile.cuh
 * @brief Participant-local scalar BF16 router tile with the original 256-lane arithmetic.
 *
 * Each (token, expert, virtual lane) owns exactly the old increasing-K FMA
 * chain. Both reduction levels retain the old shuffle edges; only the
 * inter-warp folds are assigned to more physical lanes. Activation words
 * stay lane-owned and feed all expert chains without repeated global loads.
 */
#pragma once

#include <cstddef>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace llaminar2::deepseek4::cuda::prefill_router
{
    inline constexpr unsigned kThreads = 256, kWarp = 32, kWarps = kThreads/kWarp;

    /** @brief Exactly the warp partials consumed after the tile's producer join. */
    template<unsigned Rows, unsigned Experts>
    struct FoldBank { float sums[Rows][Experts][kWarps]; };

    /** @brief Fold an original virtual warp in its unchanged descending order. */
    __device__ __forceinline__ float originalWarpFold(float sum)
    {
#pragma unroll
        for (int delta = 16; delta; delta >>= 1)
            sum += __shfl_down_sync(0xffffffffu, sum, delta);
        return sum;
    }

    /** @brief Fold four independent original eight-warp reductions per physical warp. */
    template<unsigned Rows, unsigned Experts>
    __device__ __forceinline__ void commit(const FoldBank<Rows, Experts> &bank,
        float *out, unsigned pitch, unsigned liveRows, unsigned liveExperts)
    {
        static_assert((Rows*Experts)%4 == 0);
        const auto lane = threadIdx.x % kWarps;
        // There are eight original warp winners. The first two edges of the
        // 32-lane fold add positive zero to each winner; do not elide them.
        for (unsigned v = threadIdx.x/kWarps; v < Rows*Experts; v += kThreads/kWarps)
        {
            const unsigned r = v/Experts, e = v%Experts;
            const bool live = r < liveRows && e < liveExperts;
            float sum = live ? bank.sums[r][e][lane] : 0.0f;
            sum = __fadd_rn(__fadd_rn(sum, 0.0f), 0.0f);
#pragma unroll
            for (int delta = 4; delta; delta >>= 1)
                sum += __shfl_down_sync(0xffffffffu, sum, delta, kWarps);
            if (live && lane == 0) out[static_cast<std::size_t>(r)*pitch+e] = sum;
        }
        __syncthreads(); // all readers retire before the CTA accepts its next ticket
    }

    /**
     * @brief Publish one positive row/expert rectangle without changing any score word.
     * @tparam Rows Maximum token rows in this ticket.
     * @tparam Experts Maximum expert rows in this ticket.
     * @pre The enclosing CTA has 256 threads; all execute the same tile geometry.
     * @details Each lane loads its original hidden word once per row and its
     * weight once per expert. Full and bounded rectangles share the same arithmetic.
     */
    template<unsigned Rows, unsigned Experts>
    __device__ __forceinline__ void publish(const float *hidden, const __nv_bfloat16 *gate,
        float *out, unsigned width, unsigned pitch, unsigned liveRows, unsigned liveExperts,
        FoldBank<Rows, Experts> &scratch)
    {
        float sums[Rows][Experts]{};
        const auto work = [&]<bool Full>() {
            for (unsigned k = threadIdx.x; k < width; k += kThreads)
            {
                float inputs[Rows];
#pragma unroll
                for (unsigned r = 0; r < Rows; ++r)
                    if (Full || r < liveRows) inputs[r] = hidden[static_cast<std::size_t>(r)*width+k];
#pragma unroll
                for (unsigned e = 0; e < Experts; ++e)
                    if (Full || e < liveExperts)
                    {
                        const float weight = __bfloat162float(gate[static_cast<std::size_t>(e)*width+k]);
#pragma unroll
                        for (unsigned r = 0; r < Rows; ++r)
                            if (Full || r < liveRows) sums[r][e] = __fmaf_rn(inputs[r], weight, sums[r][e]);
                    }
            }
        };
        if (liveRows == Rows && liveExperts == Experts) work.template operator()<true>();
        else work.template operator()<false>();

#pragma unroll
        for (unsigned r = 0; r < Rows; ++r)
            if (r < liveRows)
#pragma unroll
                for (unsigned e = 0; e < Experts; ++e)
                    if (e < liveExperts)
                    {
                        const float sum = originalWarpFold(sums[r][e]);
                        if (threadIdx.x%kWarp == 0) scratch.sums[r][e][threadIdx.x/kWarp] = sum;
                    }
        __syncthreads();
        commit(scratch, out, pitch, liveRows, liveExperts);
    }
}
