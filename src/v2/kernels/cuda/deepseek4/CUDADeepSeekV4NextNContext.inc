/**
 * @file CUDADeepSeekV4NextNContext.inc
 * @brief Launch the target's own hyper-connection kernels over a device-counted NextN append.
 */
#include "CUDADeepSeekV4NextNContext.h"

namespace llaminar2::deepseek4
{
namespace
{
/**
 * @brief One warp per (row, output), with the bits of the general grouped projection. That one shares each weight among 16 rows, so the one to six
 * rows of a transaction would leave the whole mixer to a single block.
 */
__global__ __launch_bounds__(cuda_detail::kThreads) void nextNContextMixerKernel(GroupedProjectionArgs a)
{
    cuda_detail::publishMixerWarps(a, static_cast<unsigned>(cuda_detail::liveRows(a.extent)));
}
} // namespace

void recordCUDADeepSeekV4NextNContextRead(const GroupedProjectionArgs &mixer, const HCReadArgs &read, void *exactStream, CUDACountedLaunches *chain)
{
    using namespace cuda_detail;
    const auto stream = explicitStream(exactStream);
    require(mixer.extent.rows > 0 && mixer.extent.liveRows && mixer.extent.rows == read.extent.rows &&
            mixer.extent.liveRows == read.extent.liveRows && mixer.groups == 1 && mixer.rank == read.hc && mixer.weight &&
            mixer.groupWidth == read.hc * read.hidden && mixer.input == read.trunk && mixer.output == read.mixes && mixer.output &&
            (mixer.format != WeightFormat::Q8_0 || mixer.groupWidth % 32 == 0), "NextN context mixer and read must share counted rows");
    require(read.head && read.hc > 0 && read.hc <= 4 && read.trunk && read.scale && read.base && read.gain && read.output &&
            !read.post && !read.comb, "NextN context needs only the normalized pre-attention read");
    CUDACountedLaunches alone;
    auto &to = chain ? *chain : alone;
    CUDACountedGrid grid{.count = mixer.extent.liveRows, .capacity = mixer.extent.rows, .kept = mixer.extent.rows,
        .tasks = static_cast<unsigned>(mixer.rank), .tasksPerBlock = static_cast<unsigned>(kWarps)};
    to.add(reinterpret_cast<const void *>(nextNContextMixerKernel), grid, kThreads, 0u, mixer);
    grid.tasks = grid.tasksPerBlock = 1u;
    to.add(reinterpret_cast<const void *>(hcReadKernel<true>), grid, kThreads, 0u, read);
    if (!chain) alone.record(stream);
}
} // namespace llaminar2::deepseek4
