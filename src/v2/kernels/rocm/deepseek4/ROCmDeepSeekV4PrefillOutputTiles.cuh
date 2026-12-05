/**
 * @file ROCmDeepSeekV4PrefillOutputTiles.cuh
 * @brief Original prefill attention-output phases for a resident HIP post-attention program.
 *
 * The grouped low-rank stripe, full projection and ordered HC write remain
 * separate numerical publications. Grid joins, not kernel boundaries, retire
 * each producer. No child graph or device launch is recorded by these leaves.
 */
#pragma once

#include "ROCmDeepSeekV4DecodeOutput.h"
#include "ROCmDeepSeekV4PrefillQ8OutputTile.cuh"
#include "kernels/rocm/gemm/ROCmResidentProjectionWave.cuh"
#include "kernels/rocm/gemm/ROCmNativeQuantisedResidentBK64.cuh"
#include "kernels/common/DeviceRowRange.h"
#include <algorithm>
#include <limits>

namespace llaminar2::deepseek4::rocm::post_attention
{
    namespace wave = ::llaminar2::rocm::resident_projection;
    namespace tiles = ::llaminar2::rocm::prefill;

    /** @brief Exact participant-local reuse of the attention-output publication roles. */
    /** @brief Original layout selects its resident stripe reader during capture preparation. */
    enum class PrefillOutputStripeReader : std::uint8_t { Original, PipelinedQ8 };

    /** @brief CTA-local temporaries of the complete original grouped projection. */
    struct PrefillGroupedOutputScratch
    {
        float activation[rocm_detail::kProjectionRowTile][rocm_detail::kProjectionColumns];
        PrefillQ8OutputTileScratch packed;
    };

    /** @brief Exact participant-local reuse of the attention-output publication roles. */
    struct PrefillOutputTiles
    {
        GroupedProjectionArgs lowRank;
        wave::ResidentProjectionWave<1u> output;
        HCWriteArgs trunk;
        wave::ResidentDenseK32Bank bank;
        unsigned groupTiles;
        PrefillOutputStripeReader stripeReader;
        ::llaminar2::NativeEmbeddingIQTables tables;
    };

    /** @brief One CTA can recycle the same bytes across the two projections. */
    union PrefillOutputScratch
    {
        PrefillGroupedOutputScratch grouped;
        wave::ResidentProjectionScratch projection;
    };

    /** @brief Authenticate the original stripe, full projection, HC edges and admitted K32 bank. */
    inline PrefillOutputTiles preparePrefillOutputTiles(DeviceId device, DeviceRowRange rows,
        const DecodeOutputBinding &binding, ::llaminar2::NativeEmbeddingIQTables tables)
    {
        const auto capacity = rows.physicalRows();
        const auto owner = rows.captureIdentity();
        const auto &a = binding.lowRank;
        const auto &h = binding.trunk;
        const auto extentMatches = [&](const RowExtent &e) { return e.rows == capacity && e.liveRows == owner.count; };
        if (!device.is_rocm() || capacity <= 0 || !owner.count || owner.first_physical_row != 0 ||
            owner.repeats_per_row != 1 || owner.count_capacity != capacity || !extentMatches(a.extent) ||
            !extentMatches(h.extent) || a.groups <= 0 || a.rank <= 0 || a.groupWidth <= 0 ||
            a.rank > std::numeric_limits<int>::max() / a.groups || !a.input || !a.output || !a.weight ||
            a.input == a.output || !binding.projection || a.output == binding.projection || h.block != binding.projection ||
            !h.trunk || !h.output || !h.post || !h.comb || h.hidden <= 0 || h.hc <= 0 || h.hc > 4 ||
            (a.format != WeightFormat::Q8_0 && a.format != WeightFormat::FP32 && a.format != WeightFormat::BF16) ||
            (a.format == WeightFormat::Q8_0 && a.groupWidth % 32))
            throw std::invalid_argument("DeepSeek-V4 prefill output requires original count, projection and HC operands");
        if (static_cast<std::uint64_t>(capacity) * a.rank * a.groups > std::numeric_limits<int>::max() ||
            static_cast<std::uint64_t>(capacity) * h.hidden > std::numeric_limits<int>::max())
            throw std::overflow_error("DeepSeek-V4 prefill output flattened work exceeds its native work ABI");
        const auto k = static_cast<unsigned>(a.rank * a.groups);
        PrefillOutputTiles result{.lowRank = a, .output = {.input = a.output, .reduction = k}, .trunk = h,
            .bank = {binding.codes.data(), binding.scales.data()},
            .groupTiles = static_cast<unsigned>(a.groups) *
                tiles::residentBK64Tiles(static_cast<unsigned>(a.rank), rocm_detail::kProjectionOutputsPerCTA),
            .stripeReader = admitsPipelinedQ8PrefillOutput(a) ? PrefillOutputStripeReader::PipelinedQ8
                                                             : PrefillOutputStripeReader::Original,
            .tables = tables};
        wave::bindResidentProjection(result.output, device, binding.outputWeights, binding.projection, h.hidden,
            static_cast<unsigned>(capacity), tables);
        const auto elements = static_cast<std::size_t>(capacity) * k;
        if (result.output.packs && (!result.bank.codes || !result.bank.scales || k % 32u ||
            reinterpret_cast<std::uintptr_t>(result.bank.codes) % 16u || binding.codes.size() < elements ||
            binding.scales.size() < elements / 32u))
            throw std::invalid_argument("DeepSeek-V4 prefill output lacks the admitted dense K32 publication");
        return result;
    }

    /** @return Useful geometry of the largest of the three output roles, before native residency limits. */
    __device__ __host__ inline unsigned prefillOutputWork(const PrefillOutputTiles &a, unsigned rows)
    {
        const auto grouped = tiles::residentBK64Tiles(rows, rocm_detail::kProjectionRowTile) * a.groupTiles;
        const auto output = wave::residentProjectionWavePeak(a.output, rows);
        const auto hc = tiles::residentBK64Tiles(rows * static_cast<unsigned>(a.trunk.hidden), rocm_detail::kThreads);
        const auto projection = grouped > output ? grouped : output;
        return projection > hc ? projection : hc;
    }

    /**
     * @brief Run output/HC roles inside an already admitted post-attention grid.
     * @param a Original grouped and full projection operands, and HC destination.
     * @param rows The active device prefix (not admitted capacity).
     * @param scratch CTA-exclusive scratch through the final output tile.
     * @param grid Parent cooperative group; joins order FP32/K32 publications and the FFN trunk reader.
     */
    template<tiles::ResidentBK64TileDomain Domain>
    __device__ __forceinline__ void publishPrefillAttentionOutput(const PrefillOutputTiles &a, unsigned rows,
        PrefillOutputScratch &scratch, cooperative_groups::grid_group grid)
    {
        static_assert(rocm_detail::kThreads == wave::kResidentProjectionThreads);
        const auto work = tiles::residentBK64Tiles(rows, rocm_detail::kProjectionRowTile) * a.groupTiles;
        for (auto task = blockIdx.x; task < work; task += gridDim.x)
        {
            const auto groupTile = task % a.groupTiles;
            const auto first = (task / a.groupTiles) * rocm_detail::kProjectionRowTile;
            const auto left = rows - first;
            const auto count = min(left, static_cast<unsigned>(rocm_detail::kProjectionRowTile));
            if (a.stripeReader == PrefillOutputStripeReader::PipelinedQ8)
                executePipelinedQ8PrefillOutputTile(a.lowRank, groupTile, first, count,
                    scratch.grouped.activation, scratch.grouped.packed);
            else
                rocm_detail::executeGroupedProjectionTile(a.lowRank, static_cast<int>(groupTile),
                    static_cast<int>(first), static_cast<int>(count), scratch.grouped.activation);
            __syncthreads();
        }
        // All low-rank rows are materialized (in FP32) before the resident wave
        // reuses the CTA scratch and touches the shared dense activation bank.
        grid.sync();
        ::llaminar2::rocm_q8_residual::NativeDecoder decoder(a.tables);
        wave::publishResidentProjectionWave(a.output, a.bank, rows, scratch.projection, grid, decoder);
        const auto width = static_cast<unsigned>(a.trunk.hidden);
        for (auto column = blockIdx.x * rocm_detail::kThreads + threadIdx.x;
             column < rows * width; column += gridDim.x * rocm_detail::kThreads)
            rocm_detail::publishHCColumn(a.trunk, column / width, static_cast<int>(column % width), a.trunk.block[column]);
        grid.sync();
    }
} // namespace llaminar2::deepseek4::rocm::post_attention
