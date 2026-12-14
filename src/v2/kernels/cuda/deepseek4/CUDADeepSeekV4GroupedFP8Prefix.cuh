/** @file CUDADeepSeekV4GroupedFP8Prefix.cuh
 * @brief Reduced HC, FP32 mixer and paired router for the Hopper routed owner.
 * The generic wave references separately compiled BK64 device functions.
 * This closed F32 trip uses its original tile directly so WGMMA has no extern calls.
 */
#pragma once
namespace llaminar2::deepseek4::cuda::post_attention::fp8_prefix
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    static_assert(4*sizeof(scored256::Stage) <= kGroupedFP8DynamicBytes);
#endif
    __device__ __forceinline__ void publish(const PrefillBF16PostAttentionPrefix &a, unsigned rows,
        PrefillBF16PostAttentionScratch<1024,16> &scratch, cooperative_groups::grid_group grid,
        inline_dense::Scratch *dense, std::uint16_t *plane)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
        static_assert(countedPostRoundsRouter(kCountedPostInlineArithmetic));
        publishResidentAttentionHC(a.attention.trunk, rows, grid);
        const auto &mix = a.ffnMix;
        const auto &projection = mix.projections[0];
        const auto cols = tiles::residentBK64Tiles(projection.columns, wave::kResidentFloatingColumns);
        const auto count = tiles::residentBK64Tiles(rows, wave::kResidentFloatingRows) * cols;
        for (auto tile = blockIdx.x; tile < count; tile += gridDim.x)
        {
            const unsigned r = tile / cols * wave::kResidentFloatingRows;
            const unsigned c = tile % cols * wave::kResidentFloatingColumns;
            wave::publishResidentFloatingTile<wave::fp::NativeWeight::FP32,true>(projection,
                [&](unsigned row, unsigned k) { return mix.input[static_cast<std::size_t>(row) * mix.reduction + k]; },
                mix.reduction, r, min(rows-r, wave::kResidentFloatingRows), c, scratch.projection.floating);
        }
        grid.sync();
        hc_warp::publishRows<true>(a.ffnRead, rows, scratch.ffnReadWarp);
        grid.sync();
        const auto experts = static_cast<unsigned>(a.routes.selection.experts);
        const auto hidden = static_cast<unsigned>(a.ffnRead.hidden);
            if (hidden == 4096 && experts == 256 && a.routes.selection.topK == 6 &&
            !a.routes.selection.hashTable && !(reinterpret_cast<std::uintptr_t>(a.routerGate) & 15u) &&
            !(reinterpret_cast<std::uintptr_t>(a.ffnRead.output) & 15u))
        {
            for (unsigned i = blockIdx.x * 256 + threadIdx.x; i < rows * 512; i += gridDim.x * 256)
            {
                const auto *p = reinterpret_cast<const float4 *>(a.ffnRead.output) + i * 2;
                const float4 l = p[0], h = p[1];
                reinterpret_cast<uint4 *>(plane)[i] = make_uint4(inline_dense::pairRN(l.x,l.y),
                    inline_dense::pairRN(l.z,l.w), inline_dense::pairRN(h.x,h.y), inline_dense::pairRN(h.z,h.w));
            }
            grid.sync();
            for (unsigned t = blockIdx.x; t < 4 * ((rows + 127) / 128); t += gridDim.x)
            {
                const unsigned r = t / 4 * 128, e = t % 4 * 64;
                scored256::project(reinterpret_cast<scored256::Stage *>(dense), plane + r * 4096,
                    reinterpret_cast<const std::uint16_t *>(a.routerGate) + e * 4096,
                    a.routes.logits + r * 256 + e, rows - r);
            }
            grid.sync();
            scored256::select(a.routes, rows);
            grid.sync();
            return;
        }
            inline_dense::publishRounded(a.ffnRead.output, plane, hidden, rows, grid);
        {
            const inline_dense::Projection p{reinterpret_cast<const std::uint16_t *>(a.routerGate),
                a.routes.logits, experts, hidden};
            for (auto task = blockIdx.x; task < inline_dense::tasks(rows, experts); task += gridDim.x)
                inline_dense::project(p, *dense, task, rows, plane);
        }
        grid.sync();
        publishScoredPostAttentionRoutes(a.routes, rows, scratch.routing, grid);
#endif
    }
}
