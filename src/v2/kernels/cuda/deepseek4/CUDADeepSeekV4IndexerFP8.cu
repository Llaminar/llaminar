#include "kernels/deepseek4/CUDADeepSeekV4RowPrimitives.cuh"
#include "CUDADeepSeekV4IndexerRadix.cuh"
#include "CUDADeepSeekV4IndexerFP8KeyMajor.cuh"
#include "kernels/deepseek4/DeepSeekV4FP8IndexerTiling.h"
#include "kernels/common/CountedIndexerPass.h"
#include "kernels/common/OrderedVisibleTileWork.h"
#include <cooperative_groups.h>

namespace llaminar2::deepseek4::cuda::indexer_fp8
{
namespace {
/** @brief Cooperative scoring and selection over the original bounded score slab. */
__global__ __launch_bounds__(kThreads, 1) void shortlist(
    const __grid_constant__ IndexerTopKArgs args, unsigned resident)
{
    const auto rows = static_cast<unsigned>(cuda_detail::liveRows(args.extent));
    if (!rows || args.positions[0] < 0 || blockDim.x != kThreads)
        cuda_detail::invalidDeviceState();
    const auto start = static_cast<unsigned>(args.positions[0]);
    const auto pass = CountedIndexerPass::forChunk(start, rows, 4, args.topK,
                                                    args.poolRows, args.scoreRows);
    const bool keyMajor = fp8IndexerTiling(pass.pitch) == FP8IndexerTiling::KeyMajor;
    if (gridDim.x != fp8IndexerGrid(pass.pitch, pass.rows, resident))
        cuda_detail::invalidDeviceState();
    const auto grid = cooperative_groups::this_grid();
    extern __shared__ __align__(1024) std::uint8_t scratch[];
    auto &bank = *reinterpret_cast<ResidentBank *>(scratch);
    if (keyMajor) {
        const auto competitive = OrderedVisibleTileSpan::atOrAfter(start, rows, (args.topK + 1u)*4u - 1u);
        for (auto r = competitive.skipped + blockIdx.x; r < rows; r += gridDim.x)
            prepareKeyMajorQuery(args, r, bank);
        grid.sync();
    }
    for (unsigned base = 0; base < rows;) {
        const auto count = min(pass.rows, rows - base);
        const auto span = OrderedVisibleTileSpan::atOrAfter(start + base, count,
                                                            (args.topK + 1u)*4u - 1u);
        if (keyMajor && span.rows) {
            const auto offset = base + span.skipped;
            scoreKeyMajor(args.query + std::size_t(offset)*kQueryBytes,
                          args.weights + std::size_t(offset)*64, args.pool,
                          args.scores + std::size_t(span.skipped)*pass.pitch,
                          start + offset, span.rows, pass.pitch, bank);
        } else for (auto r = blockIdx.x*kQueryGroup; r < span.rows; r += gridDim.x*kQueryGroup) {
            const auto offset = span.skipped + r;
            scoreGroup(args, start, base + offset, offset, min(kQueryGroup, span.rows - r),
                       pass.pitch, *reinterpret_cast<ResidentBank *>(scratch));
        }
        if (span.rows) grid.sync();
        auto &radix = counted_indexer::radixBank(scratch);
        // scratch is this launch's dynamic base: keys that fit after the bank are staged once.
        const auto stageWords = counted_indexer::radixStageWords();
        for (auto r = blockIdx.x; r < count; r += gridDim.x) {
            const auto visible = counted_indexer::visibleKeys(args, start + base + r);
            counted_indexer::publishShortlistRow<kThreads>(args, base + r, r, visible,
                                                            true, pass.pitch, radix, stageWords);
            __syncthreads();
        }
        base += count;
        if (base < rows && span.rows) grid.sync();
    }
}
}

const void *shortlistEntry() noexcept { return reinterpret_cast<const void *>(shortlist); }
unsigned shortlistSharedBytes() noexcept { return sizeof(ResidentBank) + 3*kQueryGroup*kQueryBytes; }
}
