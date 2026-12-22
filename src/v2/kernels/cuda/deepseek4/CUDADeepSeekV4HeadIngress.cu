/**
 * @file CUDADeepSeekV4HeadIngress.cu
 * @brief Final HC residual publication, live row selection, head projection and normalized read.
 *
 * The last FFN may publish two separate FP32 operands. Read each once, preserving
 * the add rounding point before HC. Every live trunk row is still committed for
 * consumers of the residual. Only the selected row enters a compact head mixer;
 * neither a combined FFN allocation nor a borrowed query row is needed here.
 */
#include "CUDADeepSeekV4HeadIngress.h"
#include "CUDADeepSeekV4IngressFFN.cuh"
#include "CUDADeepSeekV4DSparkHCTape.cuh"
#include "backends/cuda/CUDADeferredKernelLaunch.h"
#include "kernels/common/NativeCooperativeKernel.cuh"
#include "kernels/cuda/gemm/CUDAResidentProjectionWave.cuh"
#include "kernels/deepseek4/CUDADeepSeekV4RowPrimitives.cuh"

#include <cooperative_groups.h>
#include <limits>
#include <stdexcept>

namespace llaminar2::deepseek4::cuda
{
namespace
{
    namespace wave = ::llaminar2::cuda::resident_projection;
    using Native = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>;
    constexpr unsigned threads = cuda_detail::kThreads;
    static_assert(threads == wave::kResidentProjectionThreads);

    /** @brief The selector and the work node share this exact image and task bound. */
    struct HeadWork
    {
        DeviceRowRange rows;
        IngressFFN prior;
        HCReadArgs read;
        const std::int32_t *selectedLength;
        wave::ResidentProjectionWave<1> mix;
        wave::ResidentDenseK32Bank bank;
        DSparkHCTapeView tape;

        __host__ __device__ unsigned blocks(unsigned live, unsigned resident) const
        {
            if (!live) return 0;
            const unsigned outputRows = selectedLength ? 1u : live;
            const unsigned columns = live * static_cast<unsigned>(read.hidden);
            unsigned tasks = (columns - 1u) / threads + 1u;
            const unsigned projection = wave::residentProjectionWavePeak(mix, outputRows);
            if (tasks < projection) tasks = projection;
            if (tasks < outputRows) tasks = outputRows;
            return tasks < resident ? tasks : resident;
        }
    };

    /** @brief Each wave retires its readers before the next wave uses this CTA overlay. */
    union HeadScratch
    {
        wave::ResidentProjectionScratch projection;
        cuda_detail::HCReadScratch hc;
    };

    __global__ __launch_bounds__(threads) void terminalHeadIngress(const __grid_constant__ HeadWork work, unsigned resident)
    {
        const unsigned live = work.rows.activeRows();
        if (!live || gridDim.x != work.blocks(live, resident)) cuda_detail::invalidDeviceState();
        const auto grid = cooperative_groups::this_grid();
        const unsigned width = work.read.hidden;
        visitFFNColumns(work.prior, live, width, [&](unsigned i, float value) {
            if (work.tape.bank)
                publishDSparkHCTapeColumn(work.prior.write, i / width, static_cast<int>(i % width), value, live, work.tape);
            else cuda_detail::publishHCColumn(work.prior.write, i / width, i % width, value);
        });
        grid.sync(); // The selected row may span any subset of the publishing CTAs.

        unsigned rows = live;
        auto read = work.read;
        const auto &mix = work.mix;
        if (work.selectedLength)
        {
            // Same clamped terminal index as requestTerminalRowsSelectFP32Kernel.
            const int length = *work.selectedLength;
            const unsigned selected = min(max(length, 1), work.rows.physicalRows()) - 1;
            if (selected >= live) cuda_detail::invalidDeviceState();
            read.trunk += static_cast<std::size_t>(selected) * mix.reduction;
            rows = 1u;
        }
        __shared__ HeadScratch scratch;
        if (mix.packs) wave::publishResidentDenseK32(read.trunk, mix.reduction, rows, work.bank, grid);
        wave::publishResidentProjectionWaveTiles(mix, work.bank, rows, scratch.projection, grid,
            [&](unsigned r, unsigned k) { return read.trunk[static_cast<std::size_t>(r) * mix.reduction + k]; }, read.trunk);
        for (unsigned r = blockIdx.x; r < rows; r += gridDim.x)
        {
            cuda_detail::executeHCReadRow<false, cuda_detail::HCCoefficientOwnership::Cell>(read, r, scratch.hc);
            __syncthreads();
        }
    }

#if CUDART_VERSION >= 13000
    __global__ void selectTerminalHeadIngress(cudaGraphDeviceNode_t handle, const __grid_constant__ HeadWork work,
        unsigned resident)
    {
        const auto blocks = work.blocks(work.rows.activeRows(), resident);
        if (blocks && cudaGraphKernelNodeSetGridDim(handle, dim3(blocks)) != cudaSuccess) __trap();
        if (cudaGraphKernelNodeSetEnabled(handle, blocks != 0) != cudaSuccess) __trap();
    }
#endif
}

struct HeadIngressProgram::Impl
{
    HeadWork work;
    NativeCooperativeKernelAdmission admission;
};

HeadIngressProgram HeadIngressProgram::prepare(DeviceId device, const HeadIngressBinding &b,
    std::uint64_t generation, NativeCoResidencyReservation reserve)
{
    const auto &h = b.read;
    const auto &w = b.prior.write;
    const int capacity = b.rows.physicalRows();
    const int outputs = b.selectedLength ? 1 : capacity;
    const auto extent = b.rows.captureIdentity();
    if (!device.is_cuda() || capacity <= 0 || (b.tape && (extent.count || b.prior.routed || b.prior.cohort.present())) ||
        extent.count_capacity != capacity || extent.first_physical_row != 0 || extent.repeats_per_row != 1 ||
        w.extent.rows != capacity || w.extent.liveRows != b.rows.countOwner() ||
        !b.prior.validSources() || !w.post || !w.comb || !w.trunk || w.output != w.trunk || h.trunk != w.trunk ||
        w.hidden <= 0 || w.hc < 1 || w.hc > 4 || w.hc != h.hc || w.hidden != h.hidden ||
        w.hidden > std::numeric_limits<int>::max() / w.hc / capacity || !h.head || !h.gain || !h.scale || !h.base ||
        !h.output || h.post || h.comb || h.mixed || h.extent.rows != outputs ||
        h.extent.liveRows != (b.selectedLength ? nullptr : b.rows.countOwner()) ||
        (b.selectedLength && (!b.rows.countOwner() || capacity == 1)) ||
        h.mixes != b.mixer.output || b.mixer.columns != h.hc || h.output == h.trunk || h.output == h.mixes ||
        h.output == w.block || h.output == b.prior.routed || h.mixes == w.block || h.mixes == b.prior.routed)
        throw std::invalid_argument("DeepSeek-V4 terminal head ingress lost its original FFN, trunk or head row authority");
    HeadWork work{b.rows, b.prior, h, b.selectedLength, {}, {}, {}};
    if (b.tape) work.tape = sealDSparkHCTape(w, *b.tape);
    work.mix.input = h.trunk;
    work.mix.reduction = static_cast<unsigned>(h.hc * h.hidden);
    wave::bindResidentProjection(work.mix, device, b.mixer.weights, b.mixer.output, h.hc, outputs);
    if (work.mix.packs)
    {
        const std::size_t elements = static_cast<std::size_t>(outputs) * work.mix.reduction;
        if (work.mix.reduction % 32 || b.codes.size() < elements || b.scales.size() < elements / 32)
            throw std::invalid_argument("DeepSeek-V4 terminal head has no complete K32 workspace");
        work.bank = {b.codes.data(), b.scales.data()};
    }
    auto admission = Native::prepare(device, reinterpret_cast<const void *>(terminalHeadIngress), threads, 0,
        generation, NativeResidentLaunchPolicy::Cooperative, reserve);
    return HeadIngressProgram(std::make_shared<const Impl>(Impl{work, admission}));
}

void HeadIngressProgram::record(void *stream, std::uint64_t generation) const
{
    const auto native = static_cast<cudaStream_t>(stream);
    if (!impl_ || !native || native == cudaStreamLegacy || native == cudaStreamPerThread ||
        generation != impl_->admission.generation())
        throw std::invalid_argument("DeepSeek-V4 terminal head requires its prepared stream and generation");
    auto work = impl_->work;
    auto resident = impl_->admission.maximumGrid();
    void *args[]{&work, &resident};
    if (!work.rows.countOwner())
    {
        Native::launch(impl_->admission, args, work.blocks(static_cast<unsigned>(work.rows.physicalRows()), resident), stream, generation);
        return;
    }
#if CUDART_VERSION >= 13000
    cudaGraphDeviceNode_t handle{};
    void *controlArgs[]{&handle, &work, &resident};
    cudaKernelNodeParams control{};
    control.func = reinterpret_cast<void *>(selectTerminalHeadIngress);
    control.gridDim = control.blockDim = dim3(1);
    control.kernelParams = controlArgs;
    cudaKernelNodeParams task{};
    task.func = const_cast<void *>(impl_->admission.function());
    task.gridDim = dim3(1);
    task.blockDim = dim3(threads);
    task.kernelParams = args;
    const auto status = appendCUDADeferredKernelLaunch(native, control, 3u, task, CUDACapturedKernelGrid::Cooperative);
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("DeepSeek-V4 terminal head recording: ") + cudaGetErrorString(status));
#else
    throw std::runtime_error("DeepSeek-V4 counted terminal head requires CUDA 13 graph work nodes");
#endif
}
} // namespace llaminar2::deepseek4::cuda
