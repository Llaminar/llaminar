/**
 * @file CUDADeepSeekV4PrefillSharedExpert.cuh
 * @brief Original dense shared-expert prefill, within the resident DeepSeek-V4 layer.
 *
 * The shared branch does not have a router or an expert grouping directory.
 * It uses the original dense projection packets and fast-math SwiGLU, not
 * the separate expert-route K32 numerical contract. The original FP32 gate
 * and up scratch remain observable after the model-authored clamp.
 */
#pragma once

#include "CUDADeepSeekV4GroupedPostExperts.cuh"
#include "kernels/common/DeviceSwiGLUNumericalContract.h"
#include "kernels/cuda/gemm/CUDAResidentProjectionWave.cuh"

namespace llaminar2::deepseek4::cuda::post_attention
{
    namespace wave = ::llaminar2::cuda::resident_projection;

    /** @brief The dense shared triplet and its original serialized dense workspace. */
    struct NativeDenseSharedPrefill
    {
        wave::ResidentProjectionWave<2u> gateUp; ///< Original normalized FP32 input, two separately prepared weights.
        wave::ResidentProjectionWave<1u> down;   ///< Gate/up expression or its exact K32 publication.
        wave::ResidentDenseK32Bank bank;         ///< Reused after all consumers of each previous phase have joined.
        float operandLimit;                     ///< Model-authored FP32 gate ceiling and symmetric up limit.
    };

    /** @brief Original shared-expert preparation and its physically disjoint FP32 publication. */
    struct NativeSharedVerifier
    {
        DeviceNativeQuantisedMatrixDesc gate, up, down;
        int gateParts, downParts;
        float operandLimit;
        std::int8_t *codes;
        float *scales;
        float *output;
        MoEGroupedSourceRows sourceRows = MoEGroupedSourceRows::contiguous(1);
    };

    /** @brief One CTA reuses its native argument storage after the Gate/Up grid join. */
    struct VerifierSharedTileScratch
    {
        alignas(expert::ResidentExpertGroups) std::byte group[sizeof(expert::ResidentExpertGroups)];
        union
        {
            alignas(expert::ResidentExpertGateUp) std::byte gate[sizeof(expert::ResidentExpertGateUp)];
            alignas(expert::ResidentExpertDown) std::byte down[sizeof(expert::ResidentExpertDown)];
        } args;
        expert::ResidentExpertIMMAScratch tile;
    };

    /** @brief Run the original one-expert grouped K32/SwiGLU and ordered Down arithmetic on all exact rows. */
    __device__ __forceinline__ void publishVerifierShared(const NativeSharedVerifier &a,
        const std::int8_t *hiddenCodes, const float *hiddenScales, int width, unsigned rows,
        VerifierSharedTileScratch &scratch, cooperative_groups::grid_group grid)
    {
        const auto rowTiles = ::llaminar2::cuda::prefill::residentBK64Tiles(rows, expert::kGroupedImmaTileRows);
        const auto gateCols = ::llaminar2::cuda::prefill::residentBK64Tiles(a.up.n, expert::kResidentGroupedGateUpColumns);
        const auto downCols = ::llaminar2::cuda::prefill::residentBK64Tiles(width, expert::kResidentGroupedDownColumns);
        if (threadIdx.x == 0u)
        {
            ::new (static_cast<void *>(scratch.group)) expert::ResidentExpertGroups{
                nullptr, nullptr, nullptr, 1, static_cast<int>(rows), expert::ResidentExpertRows::ContiguousShared};
            ::new (static_cast<void *>(scratch.args.gate)) expert::ResidentExpertGateUp{
                hiddenCodes, hiddenScales, a.sourceRows, &a.gate, &a.up, a.codes, a.scales,
                a.up.n, width, a.gateParts, a.operandLimit};
        }
        __syncthreads();
        const auto &group = *reinterpret_cast<const expert::ResidentExpertGroups *>(scratch.group);
        const auto &gate = *reinterpret_cast<const expert::ResidentExpertGateUp *>(scratch.args.gate);
        for (auto work = blockIdx.x; work < rowTiles * gateCols; work += gridDim.x)
            expert::publishResidentExpertGateUp(gate, group, work / gateCols, work % gateCols, scratch.tile);
        grid.sync(); // Every tile consumed its arguments and published its shared-expert K32 prefix.
        if (threadIdx.x == 0u)
            ::new (static_cast<void *>(scratch.args.down)) expert::ResidentExpertDown{
                a.codes, a.scales, &a.down, nullptr, a.output, width, a.up.n, a.downParts};
        __syncthreads();
        const auto &down = *reinterpret_cast<const expert::ResidentExpertDown *>(scratch.args.down);
        for (auto work = blockIdx.x; work < rowTiles * downCols; work += gridDim.x)
            expert::publishResidentExpertDown(down, group, work / downCols, work % downCols, scratch.tile);
        grid.sync();
    }

    /** @brief Produce the original dense shared expert, without synthetic local routing. */
    template<::llaminar2::cuda::prefill::ResidentBK64TileDomain Domain>
    __device__ __forceinline__ void publishDenseSharedPrefill(const NativeDenseSharedPrefill &a, unsigned rows,
        wave::ResidentProjectionScratch &scratch, cooperative_groups::grid_group grid)
    {
        wave::publishResidentProjectionWave<Domain>(a.gateUp, a.bank, rows, scratch, grid);
        auto *const gate = a.gateUp.projections[0].output;
        auto *const up = a.gateUp.projections[1].output;
        const auto first = blockIdx.x * blockDim.x + threadIdx.x;
        const auto stride = gridDim.x * blockDim.x;
        const auto cells = rows * a.down.reduction;
        const auto swiglu = [](float g, float u) { return (g / (1.0f + expf(-g))) * u; };
        if (a.down.packs)
        {
            // Exactly one warp owns each dense K32 packet and optionally its
            // clamped operands. No other warp reads those scratch locations.
            const auto lane = threadIdx.x & 31u;
            for (auto k = first >> 5u; k < cells / 32u; k += stride >> 5u)
            {
                const auto i = static_cast<std::size_t>(k) * 32u + lane;
                float g = gate[i], u = up[i];
                if (a.operandLimit > 0.0f)
                {
                    device_swiglu_contract::clampOperands(g, u, a.operandLimit);
                    gate[i] = g;
                    up[i] = u;
                }
                wave::dense::quantizeDenseK32Warp(swiglu(g, u), a.bank.codes + i - lane, a.bank.scales + k, lane);
            }
            grid.sync();
        }
        else if (a.down.fixedKDouble)
        {
            // Same clamp and SwiGLU expression, evaluated once per (row, k)
            // instead of once per output column. The FP64 Down leaf stages
            // this FP32 bank; gate is consumed by no later reader.
            for (auto i = first; i < cells; i += stride)
            {
                float g = gate[i], u = up[i];
                if (a.operandLimit > 0.0f) device_swiglu_contract::clampOperands(g, u, a.operandLimit);
                gate[i] = swiglu(g, u);
            }
            grid.sync();
        }
        else if (a.operandLimit > 0.0f)
        {
            for (auto i = first; i < cells; i += stride)
            {
                float g = gate[i], u = up[i];
                device_swiglu_contract::clampOperands(g, u, a.operandLimit);
                gate[i] = g;
                up[i] = u;
            }
            grid.sync();
        }
        wave::publishResidentProjectionWaveTiles<Domain>(a.down, a.bank, rows, scratch, grid, [&](unsigned r, unsigned k) {
            const auto i = static_cast<std::size_t>(r) * a.down.reduction + k;
            return swiglu(gate[i], up[i]);
        }, a.down.fixedKDouble ? gate : nullptr);
    }
}
