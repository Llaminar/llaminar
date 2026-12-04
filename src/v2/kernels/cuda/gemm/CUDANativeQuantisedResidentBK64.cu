/**
 * @file CUDANativeQuantisedResidentBK64.cu
 * @brief Capture one live participant-local CUDA K32/Tensor Core projection wave.
 *
 * Capture retains the original weight and workspace, never the active rows.
 * A mutable native work handle is required for counted prefill and is disabled
 * on empty work. A cooperative barrier inside the compute wave publishes the
 * original K32 bytes/scales to every resident tensor tile, without a separate
 * pack launch, extra storage, or host intervention.
 */
#include "CUDANativeQuantisedResidentBK64.cuh"
#include "CUDADenseK32Activation.cuh"
#include "backends/cuda/CUDADeferredKernelLaunch.h"
#include "kernels/common/NativeCooperativeKernel.cuh"

#include <cooperative_groups.h>
#include <limits>
#include <stdexcept>
#include <string>

namespace llaminar2::cuda::prefill
{
namespace
{
    using Geometry = ResidentBK64Geometry;
    using Native = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>;

    /** @brief Exact logical activity covering pack and tensor contraction independently. */
    struct WaveWork
    {
        unsigned packs;
        unsigned outputTiles;
        unsigned columnTiles;

        /** @return Minimum CTA stride that covers the useful wider phase within the admitted grid. */
        __host__ __device__ unsigned grid(unsigned resident) const noexcept
        {
            constexpr unsigned warps = Geometry::threads / 32u;
            const unsigned packing = residentBK64Tiles(packs, warps);
            const auto peak = packing > outputTiles ? packing : outputTiles;
            return peak < resident ? peak : resident;
        }
    };

    /** @brief Map live rows and original fixed N/K to both complete programs' exact activity. */
    __host__ __device__ WaveWork activity(const ResidentBK64Projection &projection, unsigned liveRows)
    {
        const unsigned columns = residentBK64Tiles(static_cast<unsigned>(projection.weights.n), Geometry::columns);
        return {liveRows * projection.weights.blocks_per_row,
            residentBK64Tiles(liveRows, Geometry::rows) * columns, columns};
    }

    /**
     * @brief Execute the original pack and live tensor tiles in one resident CUDA compute launch.
     * @tparam Domain Original prepared codebook domain permanently sealed into this entry.
     * @param wave Immutable operand declarations, plus a borrow of the original device row authority.
     * @param resident Exact admitted resident limit of this function, never an issued extent by itself.
     */
    template<ResidentBK64TileDomain Domain>
    __global__ __launch_bounds__(Geometry::threads) void residentBK64ProjectionKernel(
        const __grid_constant__ ResidentBK64Wave wave, unsigned resident)
    {
        const auto rows = static_cast<unsigned>(wave.rows.activeRows());
        const auto work = activity(wave.projection, rows);
        if (!rows || gridDim.x != work.grid(resident) || gridDim.y != 1u || gridDim.z != 1u) __trap();
        const auto grid = cooperative_groups::this_grid();
        constexpr unsigned warps = Geometry::threads / 32u;
        const unsigned lane = threadIdx.x & 31u;
        for (auto packet = blockIdx.x * warps + threadIdx.x / 32u; packet < work.packs; packet += gridDim.x * warps)
        {
            const auto offset = static_cast<std::size_t>(packet) * 32u;
            retained_projection::quantizeDenseK32Warp(wave.input[offset + lane],
                wave.codes + offset, wave.scales + packet, lane);
        }
        grid.sync(); // Every tile below can read any row from the exact published activation prefix.
        __shared__ ResidentBK64Scratch scratch;
        for (auto tile = blockIdx.x; tile < work.outputTiles; tile += gridDim.x)
            publishResidentBK64Tile<Domain>(wave.projection, wave.codes, wave.scales, static_cast<int>(rows),
                tile / work.columnTiles, tile % work.columnTiles, scratch);
    }

#if CUDART_VERSION >= 13000
    /** @brief Set exactly one final handle from the original live row authority, including empty work. */
    __global__ void selectResidentBK64ProjectionGrid(cudaGraphDeviceNode_t handle,
        DeviceRowRange rows, ResidentBK64Projection projection, unsigned resident)
    {
        const auto work = activity(projection, static_cast<unsigned>(rows.activeRows()));
        const auto grid = work.grid(resident);
        if (grid && cudaGraphKernelNodeSetGridDim(handle, dim3(grid)) != cudaSuccess) __trap();
        if (cudaGraphKernelNodeSetEnabled(handle, grid != 0u) != cudaSuccess) __trap();
    }
#endif
}

ResidentBK64WaveProgram ResidentBK64WaveProgram::prepare(DeviceId device, DeviceRowRange rows,
    DeviceNativeQuantisedMatrixDesc weight, const float *input, float *output,
    std::span<std::int8_t> codes, std::span<float> scales, std::uint64_t generation)
{
    const auto projection = prepareResidentBK64Projection(device, weight, output);
    const auto identity = rows.captureIdentity();
#if CUDART_VERSION < 13000
    if (identity.count)
        throw std::invalid_argument("Resident BK64 counted work requires native CUDA Graph device updates");
#endif
    const auto physicalRows = static_cast<std::uint64_t>(rows.physicalRows());
    const auto packs = physicalRows * weight.blocks_per_row;
    const auto tiles = static_cast<std::uint64_t>(residentBK64Tiles(rows.physicalRows(), Geometry::rows)) *
        residentBK64Tiles(weight.n, Geometry::columns);
    constexpr auto nativeIndexLimit = static_cast<unsigned>(std::numeric_limits<int>::max());
    if (!input || input == output || !codes.data() || !scales.data() ||
        reinterpret_cast<std::uintptr_t>(codes.data()) % alignof(uint4) != 0u ||
        identity.first_physical_row != 0 || identity.count_capacity != rows.physicalRows() ||
        identity.repeats_per_row != 1 || packs * 32u > codes.size() || packs > scales.size() ||
        packs * 32u > nativeIndexLimit || physicalRows * weight.n > nativeIndexLimit || tiles > nativeIndexLimit)
        throw std::invalid_argument("Resident BK64 wave requires its original admitted contiguous prefix and pack banks");
    // A prepared Q8_0 plane never calls the unrelated codebook leaves. Its
    // separately loaded resource image owns its native residency quote.
    const auto *const kernel = canUseResidentQ8Tile(weight)
        ? reinterpret_cast<const void *>(residentBK64ProjectionKernel<ResidentBK64TileDomain::Q8Only>)
        : reinterpret_cast<const void *>(residentBK64ProjectionKernel<ResidentBK64TileDomain::AllCodebooks>);
    return {{rows, projection, input, codes.data(), scales.data()}, Native::prepare(device, kernel,
        Geometry::threads, 0u, generation)};
}

void ResidentBK64WaveProgram::record(void *stream, std::uint64_t generation) const
{
    auto native = static_cast<cudaStream_t>(stream);
    if (!native || native == cudaStreamLegacy || native == cudaStreamPerThread || generation != resident_.generation())
        throw std::invalid_argument("Resident BK64 recording requires its exact stream and workspace generation");
    auto wave = wave_;
    unsigned maxGrid = resident_.maximumGrid();
    void *args[]{&wave, &maxGrid};
    if (!wave.rows.countOwner())
    {
        Native::launch(resident_, args, activity(wave.projection, wave.rows.physicalRows()).grid(maxGrid), stream, generation);
        return;
    }
#if CUDART_VERSION >= 13000
    cudaGraphDeviceNode_t unbound{};
    void *selectArgs[]{&unbound, &wave.rows, &wave.projection, &maxGrid};
    cudaKernelNodeParams control{}, work{};
    control.func = reinterpret_cast<void *>(selectResidentBK64ProjectionGrid);
    control.gridDim = control.blockDim = dim3(1u);
    control.kernelParams = selectArgs;
    work.func = const_cast<void *>(resident_.function());
    work.gridDim = dim3(1u); // Definition placeholder. Device authority replaces it before submission.
    work.blockDim = dim3(Geometry::threads);
    work.kernelParams = args;
    const auto status = appendCUDADeferredKernelLaunch(native, control, 4u, work, CUDACapturedKernelGrid::Cooperative);
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("Resident BK64 counted graph recording: ") + cudaGetErrorString(status));
#else
    throw std::runtime_error("Resident BK64 counted work requires native CUDA Graph device updates");
#endif
}
} // namespace llaminar2::cuda::prefill
