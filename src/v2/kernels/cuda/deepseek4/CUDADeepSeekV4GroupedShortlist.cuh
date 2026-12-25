/** @file CUDADeepSeekV4GroupedShortlist.cuh
 * @brief In-grid E4M3 score, radix selection and optional whole-stripe publication.
 *
 * Both Hopper linkage domains use the same competitive rows and reduction
 * order. A device-linked grid can have an unaligned dynamic base: WGMMA uses
 * the aligned view, but radixStageWords measures from the unshifted base.
 */
#pragma once
#include "kernels/cuda/ops/CUDAPeerPushPrefixInline.cuh"
#include "kernels/deepseek4/DeepSeekV4StripedPass.h"
#include "CUDADeepSeekV4IndexerFP8Group.cuh"
#include "CUDADeepSeekV4SelectorKeyImage.cuh"
#include "kernels/common/CountedIndexerPass.h"
#include "kernels/common/OrderedVisibleTileWork.h"

namespace llaminar2::deepseek4::cuda::pre_attention
{
namespace
{
    namespace wire = ::llaminar2::cuda::peer_push_row_sharded;

    /** @brief The original Wo reader consumes local IDs. Only the transposed
     * split reader can own a rank-major image and an exchange binding.
     * @param keys Bank of the contiguous key image, for the owner whose ingress bound one. */
    template<class Exchange = std::nullptr_t, class Keys = std::nullptr_t>
    __device__ __forceinline__ void scorePasses(const IndexerTopKArgs &args, unsigned char *aligned,
        unsigned char *storage, const Exchange &exchange = nullptr, const Keys &keys = nullptr)
    {
        constexpr bool imaged = !std::is_same_v<Keys, std::nullptr_t>;
        using Bank = std::conditional_t<imaged, indexer_fp8::KeyImageStorage, indexer_fp8::GroupStorage<2>>;
        static_assert(sizeof(Bank) <= kDynamicBytes);
        constexpr bool local = std::is_same_v<Exchange, std::nullptr_t>;
        const auto rows = static_cast<unsigned>(cuda_detail::liveRows(args.extent));
        if (!rows || args.positions[0] < 0 || args.topK != 512 || args.ratio != 4 || ((local || args.tailTile) && args.stripeDegree))
            cuda_detail::invalidDeviceState();
        const unsigned start = args.positions[0];
        const auto pass = CountedIndexerPass::forChunk(start, rows, 4, args.topK, args.poolRows, args.scoreRows);
        if (!pass.rows) cuda_detail::invalidDeviceState();
        const auto grid = cooperative_groups::this_grid();
        const bool striped = !local && args.stripeDegree != 0;
        const auto stripe = striped ? ShortlistStripe::make(args.stripeDegree, args.stripeRank, args.extent.rows, start, rows) : ShortlistStripe{};
        const unsigned total = striped ? stripe.local : rows;
        const unsigned batch = striped ? stripedBatch(stripe, pass.rows) : pass.rows;
        if (striped && total && (!pass.pitch || !batch || batch > pass.rows)) cuda_detail::invalidDeviceState();
        if constexpr (imaged)
        {
            const unsigned visible = min((start + rows) / 4u, static_cast<unsigned>(args.poolRows));
            if (visible > keys.capacity) cuda_detail::invalidDeviceState();
            if (pass.pitch) indexer_fp8::publishKeyImage(args, visible, keys); // no pitch: every key is selected, none is scored
            grid.sync();
        }
        for (unsigned base = prefillTailFirst(rows, args.tailTile); base < total;)
        {
            const unsigned count = min(batch, total - base);
            const auto span = OrderedVisibleTileSpan::atOrAfter(start + (striped ? stripe.query(base) : base), count, ShortlistStripe::threshold);
            if (span.rows && pass.pitch)
            {
                if constexpr (imaged)
                    indexer_fp8::scoreRowGroupsImage(args, start, base, span.skipped, span.rows, pass.pitch,
                        *reinterpret_cast<Bank *>(aligned), stripe, keys);
                else
                    indexer_fp8::scoreRowGroups(args, start, base, span.skipped, span.rows, pass.pitch,
                        *reinterpret_cast<Bank *>(aligned), stripe);
                grid.sync();
            }
            auto &radix = counted_indexer::radixBank(storage);
            for (unsigned r = block(); r < count; r += stride())
            {
                const auto visible = counted_indexer::visibleKeys(args, start + (striped ? stripe.query(base+r) : base+r));
                counted_indexer::publishShortlistRow<256>(args, base + r, r, visible, true, pass.pitch,
                    radix, counted_indexer::radixStageWords());
                __syncthreads();
            }
            base += count;
            grid.sync(); // Retire all readers before score reuse or sparse consumption.
        }
        if constexpr (!local)
            if (striped && stripe.sent)
            {
                if (wire::gatherPrefix(exchange, args.selected, stripe.sent, stripe.stride)) cuda_detail::invalidDeviceState();
                grid.sync();
            }
    }
}
}
