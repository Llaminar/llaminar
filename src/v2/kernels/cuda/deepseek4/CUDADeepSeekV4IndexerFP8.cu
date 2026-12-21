#include "kernels/deepseek4/DeepSeekV4IndexQueryImage.h"
#include "kernels/deepseek4/CUDADeepSeekV4RowPrimitives.cuh"
#include "CUDADeepSeekV4IndexerRadix.cuh"
#include "CUDADeepSeekV4IndexerFP8Group.cuh"
#include "kernels/common/CountedIndexerPass.h"
#include "kernels/deepseek4/DeepSeekV4StripedPass.h"
#include "kernels/common/OrderedVisibleTileWork.h"
#include <cooperative_groups.h>

namespace llaminar2::deepseek4::cuda::indexer_fp8
{
namespace {
/** @brief Cooperative scoring and selection over the original bounded score slab. */
template<IndexQueryImage Image>
__global__ __launch_bounds__(kThreads, 1) void shortlist(
    const __grid_constant__ IndexerTopKArgs args, unsigned resident)
{
    const auto rows = static_cast<unsigned>(cuda_detail::liveRows(args.extent));
    if (!rows || args.positions[0] < 0 || blockDim.x != kThreads)
        cuda_detail::invalidDeviceState();
    const auto start = static_cast<unsigned>(args.positions[0]);
    const auto pass = CountedIndexerPass::forChunk(start, rows, 4, args.topK,
                                                    args.poolRows, args.scoreRows);
    const bool striped=args.stripeDegree!=0;
    const auto stripe=striped ? ShortlistStripe::make(args.stripeDegree,args.stripeRank,args.extent.rows,start,rows) : ShortlistStripe{};
    // Groups of eight consecutive queries are one CTA tile. Never straddle stripe boundaries
    // inside a tile; only the last tile of the locally replicated suffix can be partial.
    const unsigned total=striped ? stripe.local : rows;
    const unsigned batch=striped ? stripedBatch(stripe, pass.rows) : pass.rows;
    if (striped && (!pass.pitch || !total || batch>pass.rows)) cuda_detail::invalidDeviceState();
    if (gridDim.x != min(resident, batch))
        cuda_detail::invalidDeviceState();
    const auto grid = cooperative_groups::this_grid();
    extern __shared__ __align__(1024) std::uint8_t scratch[];
    auto &bank = *reinterpret_cast<GroupBank *>(scratch);
    // FP8 ingress already published every owned row before this graph edge;
    // no in-place conversion or cooperative join is needed for those images.
    if constexpr (Image == IndexQueryImage::FloatHeads) if (pass.pitch) {
        const auto competitive = OrderedVisibleTileSpan::atOrAfter(start, rows, (args.topK + 1u)*4u - 1u);
        for (auto r = (striped?0u:competitive.skipped) + blockIdx.x; r < total; r += gridDim.x)
            prepareGroupQuery(args, striped?stripe.query(r):r, bank);
        grid.sync();
    }
    for (unsigned base = 0; base < total;) {
        const auto count = min(batch, total - base);
        const auto span = OrderedVisibleTileSpan::atOrAfter(start + (striped?stripe.query(base):base), count,
                                                            (args.topK + 1u)*4u - 1u);
        if (span.rows && pass.pitch)
        {
            scoreRowGroups(args, start, base, span.skipped, span.rows, pass.pitch, bank, stripe);
            grid.sync();
        }
        auto &radix = counted_indexer::radixBank(scratch);
        // scratch is this launch's dynamic base: keys that fit after the bank are staged once.
        const auto stageWords = counted_indexer::radixStageWords();
        for (auto r = blockIdx.x; r < count; r += gridDim.x) {
            const auto visible = counted_indexer::visibleKeys(args, start + (striped?stripe.query(base+r):base+r));
            counted_indexer::publishShortlistRow<kThreads>(args, base + r, r, visible,
                                                            true, pass.pitch, radix, stageWords);
            __syncthreads();
        }
        base += count;
        if (base < total && span.rows) grid.sync();
    }
}
}

const void *shortlistEntry(IndexQueryImage image)
{
    validateIndexQueryImage(image,true);
    return image == IndexQueryImage::SwizzledE4M3
        ? reinterpret_cast<const void *>(shortlist<IndexQueryImage::SwizzledE4M3>)
        : reinterpret_cast<const void *>(shortlist<IndexQueryImage::FloatHeads>);
}
unsigned shortlistSharedBytes() noexcept { return kGroupSharedBytes; }
}
