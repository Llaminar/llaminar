/**
 * @file CUDADeepSeekV41PostGrid.inc
 * @brief Dense products of the post grid for one geometry.
 */
#include "CUDADeepSeekV41GridProgram.cuh"
#include "CUDADeepSeekV41PostGrid.cuh"

namespace llaminar2::deepseek41::cuda_grid
{
namespace
{
template <class G> std::unique_ptr<const IGridProgram> postGridProgram(DeviceId device, const PostGridArguments &a)
{
    PostGridImage image{.a = a};
    auto &route = image.dense[static_cast<int>(PostWave::Route)];
    route[0] = denseTask(a.router, a.normalized, G::hidden, a.routerLogits, G::experts);
    route[1] = denseTask(a.sharedGate, a.normalized, G::hidden, a.sharedGateRow, G::expertWidth);
    route[2] = denseTask(a.sharedUp, a.normalized, G::hidden, a.sharedUpRow, G::expertWidth);
    image.dense[static_cast<int>(PostWave::GateUp)][0] = denseTask(a.sharedDown, a.sharedGateRow, G::expertWidth, a.shared, G::hidden);
    const bool chunk = a.extents.chunk;
    return std::make_unique<const CooperativeGrid<PostGridImage>>(device, chunk ? &deepSeekV41PostGrid<G, true> : &deepSeekV41PostGrid<G, false>,
                                                                  chunk ? sizeof(PostScratch<G, true>) : sizeof(PostScratch<G, false>), image,
                                                                  chunk ? denseWork<true>(image.dense, kPostRowTiles<G>) : denseWork<false>(image.dense, kPostRowTiles<G>));
}
} // namespace
} // namespace llaminar2::deepseek41::cuda_grid
