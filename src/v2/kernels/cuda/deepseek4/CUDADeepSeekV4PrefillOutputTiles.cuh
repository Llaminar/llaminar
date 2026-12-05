/**
 * @file CUDADeepSeekV4PrefillOutputTiles.cuh
 * @brief Original prefill attention-output phases for a resident CUDA post-attention program.
 *
 * The grouped low-rank stripe, full projection and ordered HC write remain
 * separate numerical publications. Grid joins, not kernel boundaries, retire
 * each producer. No child graph or device launch is recorded by these leaves.
 */
#pragma once

#include "CUDADeepSeekV4DecodeOutput.h"
#include "CUDADeepSeekV4PrefillQ8OutputTile.cuh"
#include "kernels/cuda/gemm/CUDAResidentProjectionWave.cuh"
#include "kernels/common/DeviceRowRange.h"
#include <algorithm>
#include <limits>

namespace llaminar2::deepseek4::cuda::post_attention
{
    namespace wave = ::llaminar2::cuda::resident_projection;
    namespace tiles = ::llaminar2::cuda::prefill;

    /** @brief Original layout selects its resident stripe reader during capture preparation. */
    enum class PrefillOutputStripeReader : std::uint8_t { Original, PipelinedQ8 };

    /** @brief Exact participant-local projection operands; no post-reduction destination is present. */
    struct PrefillProjectionTiles
    {
        GroupedProjectionArgs lowRank;
        wave::ResidentProjectionWave<1u> output;
        wave::ResidentDenseK32Bank bank;
        unsigned groupTiles;
        PrefillOutputStripeReader stripeReader;
    };

    /** @brief Complete local publication, only where wo_b needs no collective. */
    struct PrefillOutputTiles
    {
        PrefillProjectionTiles projection;
        HCWriteArgs trunk;
    };

    /** @brief CTA-local temporaries of the complete original grouped projection. */
    struct PrefillGroupedOutputScratch
    {
        float activation[cuda_detail::kProjectionRowTile][cuda_detail::kProjectionColumns];
        PrefillQ8OutputTileScratch packed;
    };

    /** @brief One CTA can recycle the same bytes across the two projections. */
    union PrefillOutputScratch
    {
        PrefillGroupedOutputScratch grouped;
        wave::ResidentProjectionScratch projection;
    };

    /** @brief Authenticate the local stripe, exact FP32 row bank and admitted K32 scratch. */
    inline PrefillProjectionTiles preparePrefillProjectionTiles(DeviceId device, DeviceRowRange rows,
        const AttentionOutputPartialBinding &binding)
    {
        const auto capacity = rows.physicalRows();
        const auto owner = rows.captureIdentity();
        const auto &a = binding.lowRank;
        if (!device.is_cuda() || capacity <= 0 || !owner.count || owner.first_physical_row != 0 ||
            owner.repeats_per_row != 1 || owner.count_capacity != capacity || a.extent.rows != capacity ||
            a.extent.liveRows != owner.count || a.groups <= 0 || a.rank <= 0 || a.groupWidth <= 0 ||
            a.rank > std::numeric_limits<int>::max() / a.groups || !a.input || !a.output || !a.weight ||
            a.input == a.output || !binding.partial.data() || a.output == binding.partial.data() ||
            a.input == binding.partial.data() || binding.columns <= 0 ||
            binding.partial.size() != static_cast<std::uint64_t>(capacity) * binding.columns ||
            (a.format != WeightFormat::Q8_0 && a.format != WeightFormat::FP32 && a.format != WeightFormat::BF16) ||
            (a.format == WeightFormat::Q8_0 && a.groupWidth % 32))
            throw std::invalid_argument("DeepSeek-V4 prefill output requires original count and exact FP32 projection operands");
        if (static_cast<std::uint64_t>(capacity) * a.rank * a.groups > std::numeric_limits<int>::max() ||
            binding.partial.size() > std::numeric_limits<int>::max())
            throw std::overflow_error("DeepSeek-V4 prefill output flattened work exceeds its native work ABI");
        const auto k = static_cast<unsigned>(a.rank * a.groups);
        PrefillProjectionTiles result{.lowRank = a, .output = {.input = a.output, .reduction = k},
            .bank = {binding.codes.data(), binding.scales.data()},
            .groupTiles = static_cast<unsigned>(a.groups) * tiles::residentBK64Tiles(a.rank, cuda_detail::kProjectionOutputsPerCTA),
            .stripeReader = admitsPipelinedQ8PrefillOutput(a) ? PrefillOutputStripeReader::PipelinedQ8
                                                             : PrefillOutputStripeReader::Original};
        wave::bindResidentProjection(result.output, device, binding.outputWeights, binding.partial.data(), binding.columns, capacity);
        const auto elements = static_cast<std::size_t>(capacity) * k;
        if (result.output.packs && (!result.bank.codes || !result.bank.scales || k % 32u ||
            reinterpret_cast<std::uintptr_t>(result.bank.codes) % 16u || binding.codes.size() < elements ||
            binding.scales.size() < elements / 32u))
            throw std::invalid_argument("DeepSeek-V4 prefill output lacks the admitted dense K32 publication");
        return result;
    }

    /** @brief Authenticate the original HC destination independently of the block's projection owner. */
    inline void requirePrefillAttentionHC(DeviceRowRange rows, const HCWriteArgs &h)
    {
        if (rows.physicalRows() <= 0 || h.extent.rows != rows.physicalRows() || h.extent.liveRows != rows.countOwner() ||
            !h.block || !h.trunk || !h.output || !h.post || !h.comb || h.hidden <= 0 || h.hc <= 0 || h.hc > 4 ||
            static_cast<std::uint64_t>(rows.physicalRows()) * h.hidden > std::numeric_limits<int>::max())
            throw std::invalid_argument("DeepSeek-V4 prefill output requires the original HC epilogue");
    }

    /** @brief Bind HC only when the projected operand is already complete on the original timeline. */
    inline PrefillOutputTiles preparePrefillOutputTiles(DeviceId device, DeviceRowRange rows,
        const DecodeOutputBinding &binding)
    {
        const auto &h = binding.trunk;
        requirePrefillAttentionHC(rows, h);
        if (h.block != binding.projection)
            throw std::invalid_argument("DeepSeek-V4 unpartitioned prefill HC must consume its original projection");
        return {preparePrefillProjectionTiles(device, rows, {binding.lowRank, binding.outputWeights,
            {binding.projection, static_cast<std::size_t>(rows.physicalRows()) * h.hidden}, h.hidden,
            binding.codes, binding.scales}), h};
    }

    /** @return Peak simultaneous work in the two resident projection roles. */
    __device__ __host__ inline unsigned prefillProjectionWork(const PrefillProjectionTiles &a, unsigned rows)
    {
        const auto grouped = tiles::residentBK64Tiles(rows, cuda_detail::kProjectionRowTile) * a.groupTiles;
        const auto output = wave::residentProjectionWavePeak(a.output, rows);
        return grouped > output ? grouped : output;
    }

    /** @return Useful work across projection and the original local HC write. */
    __device__ __host__ inline unsigned prefillOutputWork(const PrefillOutputTiles &a, unsigned rows)
    {
        const auto projection = prefillProjectionWork(a.projection, rows);
        const auto hc = tiles::residentBK64Tiles(rows * a.trunk.hidden, cuda_detail::kThreads);
        return projection > hc ? projection : hc;
    }

    /**
     * @brief Publish wo_a and wo_b for the live prefix, without touching residual state.
     * @param a Original local grouped and full-width FP32 projection operands.
     * @param rows The active device prefix (not admitted capacity).
     * @param scratch CTA-exclusive scratch through the final output tile.
     * @param grid Parent cooperative group; joins order the FP32/K32 publications.
     */
    template<tiles::ResidentBK64TileDomain Domain>
    __device__ __forceinline__ void publishPrefillAttentionProjection(const PrefillProjectionTiles &a, unsigned rows,
        PrefillOutputScratch &scratch, cooperative_groups::grid_group grid)
    {
        static_assert(cuda_detail::kThreads == wave::kResidentProjectionThreads);
        const auto work = tiles::residentBK64Tiles(rows, cuda_detail::kProjectionRowTile) * a.groupTiles;
        for (auto task = blockIdx.x; task < work; task += gridDim.x)
        {
            const auto first = (task / a.groupTiles) * cuda_detail::kProjectionRowTile;
            const auto left = rows - first;
            const auto groupTile = task % a.groupTiles;
            const auto count = min(left, static_cast<unsigned>(cuda_detail::kProjectionRowTile));
            if (a.stripeReader == PrefillOutputStripeReader::PipelinedQ8)
                executePipelinedQ8PrefillOutputTile(a.lowRank, groupTile, first, count,
                    scratch.grouped.activation, scratch.grouped.packed);
            else
                cuda_detail::executeGroupedProjectionTile(a.lowRank, static_cast<int>(groupTile),
                    static_cast<int>(first), static_cast<int>(count), scratch.grouped.activation);
            __syncthreads();
        }
        // All low-rank rows are materialized (in FP32) before the resident wave
        // reuses the CTA scratch and touches the shared dense activation bank.
        grid.sync();
        wave::publishResidentProjectionWave<Domain>(a.output, a.bank, rows, scratch.projection, grid);
    }

    /** @brief Commit reduced/complete FP32 output to the original trunk and order any FFN reader. */
    __device__ __forceinline__ void publishResidentAttentionHC(const HCWriteArgs &h, unsigned rows,
        cooperative_groups::grid_group grid)
    {
        const auto width = static_cast<unsigned>(h.hidden);
        for (auto column = blockIdx.x * cuda_detail::kThreads + threadIdx.x;
             column < rows * width; column += gridDim.x * cuda_detail::kThreads)
            cuda_detail::publishHCColumn(h, column / width, static_cast<int>(column % width), h.block[column]);
        grid.sync();
    }

    /** @brief Unchanged local order when no inter-participant sum is needed. */
    template<tiles::ResidentBK64TileDomain Domain>
    __device__ __forceinline__ void publishPrefillAttentionOutput(const PrefillOutputTiles &a, unsigned rows,
        PrefillOutputScratch &scratch, cooperative_groups::grid_group grid)
    {
        publishPrefillAttentionProjection<Domain>(a.projection, rows, scratch, grid);
        publishResidentAttentionHC(a.trunk, rows, grid);
    }
} // namespace llaminar2::deepseek4::cuda::post_attention
