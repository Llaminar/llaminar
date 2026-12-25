/**
 * @file CUDADeepSeekV4PrefillOutputTiles.cuh
 * @brief Original prefill attention-output phases for a resident CUDA post-attention program.
 *
 * The grouped low-rank stripe, full projection and ordered HC write remain
 * separate numerical publications. Grid joins, not kernel boundaries, retire
 * each producer. No child graph or device launch is recorded by these leaves.
 */
#pragma once
#include "kernels/deepseek4/DeepSeekV4PrefillArithmetic.h"
#include "kernels/deepseek4/DeepSeekV4PrefillOutputWorkspace.h"

#include "CUDADeepSeekV4DecodeOutput.h"
#include "CUDADeepSeekV4PrefillQ8OutputTile.cuh"
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/cuda/gemm/CUDAResidentFixedKDoubleTile.cuh"
#include "kernels/cuda/gemm/CUDAResidentProjectionWave.cuh"
#include "kernels/common/DeviceRowRange.h"
#include <algorithm>
#include <limits>

namespace llaminar2::deepseek4::cuda::post_attention
{
    namespace wave = ::llaminar2::cuda::resident_projection;
    namespace tiles = ::llaminar2::cuda::prefill;
    namespace fixed_double = ::llaminar2::cuda::resident_fixed_k_double;
    static_assert(fixed_double::rows == cuda_detail::kProjectionRowTile);
    static_assert(fixed_double::columns == cuda_detail::kProjectionOutputsPerCTA);

    /** @brief Original layout selects its resident stripe reader during capture preparation. */
    enum class PrefillOutputStripeReader : std::uint8_t { Original, PipelinedQ8, CountedFixedKDouble };
    /** @brief Independently selected full-width projection arithmetic. */
    enum class PrefillOutputFullReader : std::uint8_t { Original, CountedFixedKDouble };

    /** @brief Exact participant-local projection operands; no post-reduction destination is present. */
    struct PrefillProjectionTiles
    {
        GroupedProjectionArgs lowRank;
        wave::ResidentProjectionWave<1u> output;
        wave::ResidentDenseK32Bank bank;
        unsigned groupTiles;
        PrefillOutputStripeReader stripeReader;
        PrefillOutputFullReader fullReader;
        bool splitHopper = false; ///< Dedicated counted BF16 pair, never read by the generic output body.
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

    /** @brief Partition only the compiled tile bodies, never the arithmetic.
     * Hopper's RDC pre-sum must not retain the Q8 pipeline alongside both
     * other stripe readers. The original host admission selects the tile. */
    enum class StripeProgram { All, Pipelined, Direct };

    /** @brief One CTA can recycle the same bytes across the two projections. */
    union PrefillOutputScratch
    {
        PrefillGroupedOutputScratch grouped;
        wave::ResidentProjectionScratch projection;
        fixed_double::Scratch doubleMatrix;
    };
    // The FP64 cp.async ring (fixed_double::wide::Scratch) is the largest member on counted Hopper prefill.
    static_assert(sizeof(PrefillOutputScratch) >= sizeof(PrefillGroupedOutputScratch));

    /** @brief Authenticate the local stripe, exact FP32 row bank and admitted K32 scratch. */
    inline PrefillProjectionTiles preparePrefillProjectionTiles(DeviceId device, DeviceRowRange rows,
        const AttentionOutputPartialBinding &binding)
    {
        const auto capacity = rows.physicalRows();
        const auto owner = rows.captureIdentity();
        const auto &a = binding.lowRank;
        if (!device.is_cuda() || capacity <= 0 || owner.first_physical_row != 0 ||
            owner.repeats_per_row != 1 || owner.count_capacity != capacity || a.extent.rows != capacity ||
            a.extent.liveRows != owner.count || a.groups <= 0 || a.rank <= 0 || a.groupWidth <= 0 ||
            a.rank > std::numeric_limits<int>::max() / a.groups || a.groupWidth > std::numeric_limits<int>::max() / a.groups ||
            !a.input || !a.output || !a.weight ||
            a.input == a.output || !binding.partial.data() || a.output == binding.partial.data() ||
            a.input == binding.partial.data() || binding.columns <= 0 ||
            binding.partial.size() != static_cast<std::uint64_t>(capacity) * binding.columns ||
            (a.format != WeightFormat::Q8_0 && a.format != WeightFormat::FP32 && a.format != WeightFormat::BF16) ||
            (a.format == WeightFormat::Q8_0 && a.groupWidth % 32))
            throw std::invalid_argument("DeepSeek-V4 prefill output requires original row extent and exact FP32 projection operands");
        if (static_cast<std::uint64_t>(capacity) * a.rank * a.groups > std::numeric_limits<int>::max() ||
            binding.partial.size() > std::numeric_limits<int>::max())
            throw std::overflow_error("DeepSeek-V4 prefill output flattened work exceeds its native work ABI");
        const auto k = static_cast<unsigned>(a.rank * a.groups);
        PrefillProjectionTiles result{.lowRank = a, .output = {.input = a.output, .reduction = k},
            .bank = {binding.codes.data(), binding.scales.data()},
            .groupTiles = static_cast<unsigned>(a.groups) * tiles::residentBK64Tiles(a.rank, cuda_detail::kProjectionOutputsPerCTA),
            .stripeReader = admitsPipelinedQ8PrefillOutput(a) ? PrefillOutputStripeReader::PipelinedQ8
                                                             : PrefillOutputStripeReader::Original,
            .fullReader = PrefillOutputFullReader::Original};
        wave::bindResidentProjection(result.output, device, binding.outputWeights, binding.partial.data(), binding.columns, capacity);
        // Experiment: this precision/economy record names the Hopper counted
        // prefill role only. Never change the retained fixed draft or verifier
        // schedule, or convert an original non-BF16 source to enter it.
        const auto &hardware = cudaHardwareMetadata().at(device.ordinal);
        const bool countedHopper = deepseek4::deepSeekV4OutputFixedKSelected(
            owner.count != nullptr, hardware.sm_major, hardware.sm_minor);
        if (countedHopper && a.format == WeightFormat::BF16)
        {
            result.stripeReader = PrefillOutputStripeReader::CountedFixedKDouble;
            result.groupTiles = static_cast<unsigned>(a.groups) *
                tiles::residentBK64Tiles(a.rank, fixed_double::wide::columns);
        }
        result.fullReader = countedHopper && result.output.projections[0].kind == wave::ResidentProjectionEncoding::BF16
            ? PrefillOutputFullReader::CountedFixedKDouble : PrefillOutputFullReader::Original;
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
        if (a.splitHopper)
        {
            const auto stripes = tiles::residentBK64Tiles(rows, kSplitOutputRows);
            const auto grouped = stripes * static_cast<unsigned>(a.lowRank.groups) *
                tiles::residentBK64Tiles(a.lowRank.rank, kSplitOutputColumns);
            const auto full = stripes * tiles::residentBK64Tiles(a.output.projections[0].columns, kSplitOutputColumns);
            return grouped > full ? grouped : full;
        }
        const auto stripeRows = a.stripeReader == PrefillOutputStripeReader::CountedFixedKDouble
            ? fixed_double::wide::rows : static_cast<unsigned>(cuda_detail::kProjectionRowTile);
        const auto grouped = tiles::residentBK64Tiles(rows, stripeRows) * a.groupTiles;
        const auto output = a.fullReader == PrefillOutputFullReader::CountedFixedKDouble
            ? tiles::residentBK64Tiles(rows, fixed_double::wide::rows) *
                tiles::residentBK64Tiles(a.output.projections[0].columns, fixed_double::wide::columns)
            : wave::residentProjectionWavePeak(a.output, rows);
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
    template<StripeProgram Program = StripeProgram::All>
    __device__ __forceinline__ void publishPrefillLowRank(const PrefillProjectionTiles &a, unsigned rows,
        PrefillOutputScratch &scratch, cooperative_groups::grid_group grid)
    {
        static_assert(cuda_detail::kThreads == wave::kResidentProjectionThreads);
        const bool fixedStripe = Program != StripeProgram::Pipelined &&
            a.stripeReader == PrefillOutputStripeReader::CountedFixedKDouble;
        const bool pipeline = Program == StripeProgram::Pipelined ||
            (Program == StripeProgram::All && a.stripeReader == PrefillOutputStripeReader::PipelinedQ8);
        const unsigned stripeRows = fixedStripe ? fixed_double::wide::rows : cuda_detail::kProjectionRowTile;
        const auto work = tiles::residentBK64Tiles(rows, stripeRows) * a.groupTiles;
        for (auto task = blockIdx.x; task < work; task += gridDim.x)
        {
            const auto first = (task / a.groupTiles) * stripeRows;
            const auto left = rows - first;
            const auto groupTile = task % a.groupTiles;
            const auto count = min(left, stripeRows);
            if (fixedStripe)
            {
                const auto &g = a.lowRank;
                const auto perGroup = tiles::residentBK64Tiles(g.rank, fixed_double::wide::columns);
                const auto group = groupTile / perGroup;
                const auto column = (groupTile % perGroup) * fixed_double::wide::columns;
                const auto width = static_cast<unsigned>(g.groupWidth), rank = static_cast<unsigned>(g.rank);
                const fixed_double::Projection slice{.activation = g.input + group * width,
                    .weight = static_cast<const std::uint16_t *>(g.weight) + static_cast<std::size_t>(group) * rank * width,
                    .output = g.output + group * rank, .columns = rank, .reduction = width,
                    .activation_stride = g.groups * width, .output_stride = g.groups * rank};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 900
                // Admitted only on counted sm_90 (preparePrefillProjectionTiles); never
                // inline the Hopper FP64 tile into other targets' register budgets.
                (void)slice; (void)first; (void)count; (void)column;
                __trap();
#else
                fixed_double::wide::bf16Tile(slice, first, count, column, scratch.projection.doubleWide);
#endif
            }
            else if (pipeline)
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
    }

    /** @brief Publish Wo-A and its dependent Wo-B when there is no shared dense wave loop. */
    template<tiles::ResidentBK64TileDomain Domain, StripeProgram Program = StripeProgram::All, class Native = std::nullptr_t>
    __device__ __forceinline__ void publishPrefillAttentionProjection(const PrefillProjectionTiles &a, unsigned rows,
        PrefillOutputScratch &scratch, cooperative_groups::grid_group grid, Native native = nullptr)
    {
        publishPrefillLowRank<Program>(a, rows, scratch, grid);
        if (a.fullReader == PrefillOutputFullReader::CountedFixedKDouble)
        {
            const auto &w = a.output.projections[0];
            const fixed_double::Projection matrix{.activation = a.output.input, .weight = w.floating,
                .output = w.output, .columns = w.columns, .reduction = a.output.reduction,
                .activation_stride = a.output.reduction, .output_stride = w.columns};
            // Register-blocked schedule of the same per-output FP64 arithmetic.
            const auto cols = tiles::residentBK64Tiles(matrix.columns, fixed_double::wide::columns);
            const auto work = cols * tiles::residentBK64Tiles(rows, fixed_double::wide::rows);
            for (auto task = blockIdx.x; task < work; task += gridDim.x)
            {
                const auto first = (task / cols) * fixed_double::wide::rows;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 900
                (void)first;
                __trap(); // Admitted only on counted sm_90 (see the stripe reader above).
#else
                fixed_double::wide::bf16Tile(matrix, first, min(rows - first, fixed_double::wide::rows),
                    (task % cols) * fixed_double::wide::columns, scratch.projection.doubleWide);
#endif
            }
            grid.sync();
        }
        else if constexpr (std::is_same_v<Native, std::nullptr_t>)
            wave::publishResidentProjectionWave<Domain>(a.output, a.bank, rows, scratch.projection, grid);
        else native(); // Final Wo-B publication; no subsequent reader within the RDC grid.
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
