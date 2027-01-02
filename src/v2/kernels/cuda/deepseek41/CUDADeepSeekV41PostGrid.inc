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
    if (a.sharedWidth <= 0 || a.sharedWidth > G::expertWidth || a.sharedWidth % 32)
        throw std::invalid_argument("DeepSeek-V4.1 grid: " + std::to_string(a.sharedWidth) + " inner values are no part of the shared expert");
    PostGridImage image{.a = a};
    auto &route = image.dense[static_cast<int>(PostWave::Route)];
    route[0] = denseTask(a.router, a.normalized, G::hidden, a.routerLogits, G::experts);
    route[1] = denseTask(a.sharedGate, a.normalized, G::hidden, a.sharedGateRow, a.sharedWidth);
    route[2] = denseTask(a.sharedUp, a.normalized, G::hidden, a.sharedUpRow, a.sharedWidth);
    image.dense[static_cast<int>(PostWave::GateUp)][0] = denseTask(a.sharedDown, a.sharedGateRow, a.sharedWidth, a.shared, G::hidden);
    const bool chunk = a.extents.chunk;
    auto work = chunk ? denseWork<true>(image.dense, kPostRowTiles<G>) : denseWork<false>(image.dense, kPostRowTiles<G>);
    work.least = servesCPUs(a) ? 1 : 0;
    const auto entry = chunk ? (a.countsRoutes ? &deepSeekV41PostGrid<G, true, PostNotes::Routes> : &deepSeekV41PostGrid<G, true, PostNotes::None>)
        : a.times ? &deepSeekV41PostGrid<G, false, PostNotes::Times>
                  : (a.countsRoutes ? &deepSeekV41PostGrid<G, false, PostNotes::Routes> : &deepSeekV41PostGrid<G, false, PostNotes::None>);
    return std::make_unique<const CooperativeGrid<PostGridImage>>(device, entry, chunk ? sizeof(PostScratch<G, true>) : sizeof(PostScratch<G, false>), image, work);
}
} // namespace
} // namespace llaminar2::deepseek41::cuda_grid
