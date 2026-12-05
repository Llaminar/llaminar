/**
 * @file ROCmDeepSeekV4PostAttentionCommit.cuh
 * @brief Original active route bank and its existing FFN observability roots (HIP).
 *
 * The serial router-order fold and final HC write run in one grid phase. The
 * canonical bank holds FP32 preweighted contributions in original route order;
 * this commit never reorders, reassociates or pads the live route extent.
 */
#pragma once

#include "ROCmDeepSeekV4DecodeOutput.h"
#include "kernels/rocm/gemm/ROCmResidentProjectionWave.cuh"
#include "kernels/common/DeviceOrderedRouteFold.h"
#include "kernels/common/DeviceSwiGLUNumericalContract.h"

namespace llaminar2::deepseek4::rocm::post_attention
{
    /** @brief Original active route bank and its existing FFN observability roots. */
    struct PreweightedFFNCommit
    {
        const float *canonicalRoutes;  ///< [row, original top-k slot, hidden].
        int topK;
        float *routed;                ///< Original ordered routed-output intermediate.
        const float *shared;          ///< Separate complete shared expert, or no shared contribution.
        float *combined;              ///< Writable authority for the same FP32 bank read by trunk.block.
        HCWriteArgs trunk;            ///< Original shared-combined FP32 block and ordered HC views.
    };

    /** @brief Fold one already-weighted route column directly into the original ordered results. */
    __device__ __forceinline__ void commitFoldedFFNColumn(const PreweightedFFNCommit &a,
        std::size_t row, std::size_t column, std::size_t i, float routed)
    {
        a.routed[i] = routed;
        const auto combined = a.shared ? __fadd_rn(a.shared[i], routed) : routed;
        a.combined[i] = combined;
        ::llaminar2::deepseek4::rocm_detail::publishHCColumn(a.trunk, row, static_cast<int>(column), combined);
    }

    /** @brief Fold the original compact Down rows through the inverse slot plane in router order. */
    __device__ __forceinline__ void commitCompactLocalFFN(const PreweightedFFNCommit &a,
        const int *inverse, const float *compact, unsigned rows, cooperative_groups::grid_group grid)
    {
        const auto width = static_cast<std::size_t>(a.trunk.hidden);
        const auto routeCapacity = static_cast<std::size_t>(rows) * a.topK;
        for (auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             i < rows * width; i += static_cast<std::size_t>(gridDim.x) * blockDim.x)
        {
            const auto row = i / width, column = i % width;
            const auto *const route = inverse + row * a.topK;
            float routed = 0.0f;
            // Preserve explicit FP32 RN and router order, including +0 for
            // noncontributing slots. Route inversion does not reorder adds.
            for (int k = 0; k < a.topK; ++k)
            {
                const int slot = route[k];
                if (slot < -1 || (slot >= 0 && static_cast<std::size_t>(slot) >= routeCapacity)) __builtin_trap();
                routed = device_fp32_contract::add(routed,
                    slot < 0 ? 0.0f : compact[static_cast<std::size_t>(slot) * width + column]);
            }
            commitFoldedFFNColumn(a, row, column, i, routed);
        }
        grid.sync();
    }

    /**
     * @brief Perform the existing serial router-order fold and final HC write in one grid phase.
     * @param a Admitted FP32 preweighted commit with exactly the original live route slots.
     * @param rows Exact active prefix, authenticated by the parent.
     * @param grid Caller has already joined independent GPU/CPU contribution producers.
     */
    __attribute__((noinline)) __device__ void commitPreweightedFFN(const PreweightedFFNCommit &a,
        unsigned rows, cooperative_groups::grid_group grid)
    {
        const auto width = static_cast<std::size_t>(a.trunk.hidden);
        for (auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             i < rows * width; i += static_cast<std::size_t>(gridDim.x) * blockDim.x)
        {
            const auto row = i / width, column = i % width;
            const auto routed = device_ordered_route_fold::sum(a.canonicalRoutes + row * a.topK * width + column,
                width, a.topK);
            commitFoldedFFNColumn(a, row, column, i, routed);
        }
        grid.sync();
    }
} // namespace llaminar2::deepseek4::rocm::post_attention

namespace llaminar2::deepseek4::rocm::post_attention
{
    namespace wave = ::llaminar2::rocm::resident_projection;

    /** @brief The dense shared triplet and its original serialized dense workspace. */
    struct NativeDenseSharedPrefill
    {
        wave::ResidentProjectionWave<2u> gateUp; ///< Original normalized FP32 input, two separately prepared weights.
        wave::ResidentProjectionWave<1u> down;   ///< Gate/up expression or its exact K32 publication.
        wave::ResidentDenseK32Bank bank;         ///< Reused after all consumers of each previous phase have joined.
        float operandLimit;                     ///< Model-authored FP32 gate ceiling and symmetric up limit.
        ::llaminar2::NativeEmbeddingIQTables tables;
    };

    /** @brief Produce the original dense shared expert, without synthetic local routing. */
    template<::llaminar2::rocm::prefill::ResidentBK64TileDomain Domain = ::llaminar2::rocm::prefill::ResidentBK64TileDomain::AllCodebooks>
    __device__ __forceinline__ void publishDenseSharedPrefill(const NativeDenseSharedPrefill &a, unsigned rows,
        wave::ResidentProjectionScratch &scratch, cooperative_groups::grid_group grid)
    {
        ::llaminar2::rocm_q8_residual::NativeDecoder decoder(a.tables);
        wave::publishResidentProjectionWave<Domain>(a.gateUp, a.bank, rows, scratch, grid, decoder);
        auto *const gate = a.gateUp.projections[0].output;
        auto *const up = a.gateUp.projections[1].output;
        const auto first = blockIdx.x * blockDim.x + threadIdx.x;
        const auto stride = gridDim.x * blockDim.x;
        const auto cells = rows * a.down.reduction;
        const auto swiglu = [](float g, float u) { return (g / (1.0f + expf(-g))) * u; };
        if (a.down.packs)
        {
            const auto lane = threadIdx.x & 31u;
            #pragma unroll 1
            for (auto k = first >> 5u; k < cells / 32u; k += stride >> 5u)
            {
                const auto i = static_cast<std::size_t>(k) * 32u + lane;
                float g = gate[i], u = up[i];
                if (a.operandLimit > 0.0f)
                {
                    llaminar2::device_swiglu_contract::clampOperands(g, u, a.operandLimit);
                    gate[i] = g;
                    up[i] = u;
                }
                wave::dense::quantizeDenseK32Warp(swiglu(g, u), a.bank.codes + i - lane, a.bank.scales + k,
                    static_cast<int>(lane));
            }
            grid.sync();
        }
        else if (a.operandLimit > 0.0f)
        {
            #pragma unroll 1
            for (auto i = first; i < cells; i += stride)
            {
                float g = gate[i], u = up[i];
                llaminar2::device_swiglu_contract::clampOperands(g, u, a.operandLimit);
                gate[i] = g;
                up[i] = u;
            }
            grid.sync();
        }
        wave::publishResidentProjectionWaveTiles(a.down, a.bank, rows, scratch, grid, [&](unsigned r, unsigned k) {
            const auto i = static_cast<std::size_t>(r) * a.down.reduction + k;
            return swiglu(gate[i], up[i]);
        }, decoder);
    }
} // namespace llaminar2::deepseek4::rocm::post_attention
