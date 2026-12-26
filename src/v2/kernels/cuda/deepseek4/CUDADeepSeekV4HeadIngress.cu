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
        const auto publish = [&](unsigned i, float value) {
            if (work.tape.bank)
                publishDSparkHCTapeColumn(work.prior.write, i / width, static_cast<int>(i % width), value, live, work.tape);
            else cuda_detail::publishHCColumn(work.prior.write, i / width, i % width, value);
        };
        if (work.prior.sum.endpoints) visitDecodeFFNColumns(work.prior, width, publish); // Admission allows this for one fixed row only.
        else visitFFNColumns(work.prior, live, width, publish);
        grid.sync(); // The selected row may span any subset of the publishing CTAs.
        retireDecodeFFNSum(work.prior, width);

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

    /**
     * @brief The same program for one decode row or the few rows of a grouped target forward, spread over 32 workers per row.
     *
     * Four mixers with 16,384 inputs each are 262 KB of weights, but on the tiles of the general program they are one block that walks through 64
     * dependent steps. With the read behind it, also one block, that took 85 us per token on an H100. Here worker w owns the eight summation chains
     * 8w .. 8w + 7 of every 256-chain dot product and the columns that feed them, as in CUDADeepSeekV4FlowResidual.cuh. Each chain still adds its
     * products in ascending order, and every fold is the 128, 64, ..., 1 tree of the general program, so all results keep their bits.
     * The hidden row is written last. Until then its memory carries the partial sums from one grid barrier to the next. Rows share nothing but the barriers.
     */
    namespace head_row
    {
        constexpr unsigned kWorkers = 32, kMaxRows = 8, kChains = 8, kCopies = 4, kNorm = kCopies, kSums = kCopies + 1u, kMaxQuarter = 16;
        static_assert(kWorkers * kChains == threads);
        struct Scratch
        {
            alignas(16) float weight[kCopies * kMaxQuarter][kCopies][kChains]; ///< This worker's part of the mixer columns, by step of 256 inputs.
            float stream[kCopies * kMaxQuarter][kChains];                      ///< Its columns of the updated residual copies.
            float hidden[kMaxQuarter][kChains];                                ///< Its columns of the hidden row.
            float fold[kSums][threads];
            float value[kSums];
            float coefficient[kCopies];
        };
        /** @brief The common 256-leaf tree on a row in shared memory. One warp; the result is valid in lane zero. */
        __device__ __forceinline__ float foldRow(const float *row)
        {
            const unsigned lane = threadIdx.x & 31u;
            float a[4];
#pragma unroll
            for (unsigned p = 0; p < 4; ++p) a[p] = __fadd_rn(row[lane + 32u * p], row[lane + 32u * p + 128u]);
            float x = __fadd_rn(__fadd_rn(a[0], a[2]), __fadd_rn(a[1], a[3]));
#pragma unroll
            for (int d = 16; d; d >>= 1) x = __fadd_rn(x, __shfl_down_sync(0xffffffffu, x, d));
            return x;
        }
        /** @return Whether the memory and the shape of the rows fit this form. The sum of the FFN arrives here for a single row only. */
        inline bool admits(const HeadIngressBinding &b, const HeadWork &work)
        {
            const auto &h = b.read;
            const auto &mixer = work.mix.projections[0];
            return !b.rows.countOwner() && b.rows.physicalRows() <= int(kMaxRows) && !b.selectedLength && !b.prior.cohort.topK && h.hc == int(kCopies) && h.gain &&
                   h.hidden % int(threads) == 0 && h.hidden >= int(kSums * threads) && h.hidden <= int(kMaxQuarter * threads) &&
                   mixer.kind == wave::ResidentProjectionEncoding::F32 && !(reinterpret_cast<std::uintptr_t>(mixer.floating) & 15u);
        }
    }

    __global__ __launch_bounds__(threads) void terminalHeadRow(const __grid_constant__ HeadWork work)
    {
        using namespace head_row;
        const unsigned rows = work.rows.physicalRows(), row = blockIdx.x / kWorkers;
        if (gridDim.x != kWorkers * rows || (rows > 1u && work.prior.sum.endpoints)) cuda_detail::invalidDeviceState();
        const auto grid = cooperative_groups::this_grid();
        __shared__ Scratch s;
        auto write = work.prior.write;
        auto read = work.read;
        const unsigned width = read.hidden;
        write.trunk += std::size_t(row) * kCopies * width;
        write.output += std::size_t(row) * kCopies * width;
        write.post += row * kCopies;
        write.comb += row * kCopies * kCopies;
        read.output += std::size_t(row) * width;
        const unsigned t = threadIdx.x, worker = blockIdx.x % kWorkers, quarter = width / threads, steps = kCopies * quarter;
        const unsigned q = t >> 3, j = t & 7u, column = threads * q + kChains * worker + j; // of threads 0 .. 8 quarter - 1
        const bool owns = q < quarter;
        // ---- residual streams, and beside them the weights: 16 bytes per load, all requested before the first store
        if (t < threads / 2u)
        {
            if (owns)
            {
                namespace inlined = ::llaminar2::cuda::inline_rank_sum;
                const auto &sum = work.prior.sum;
                float value = work.prior.column(row * width + column);
                unsigned epoch = 0u;
                inlined::FirstLook look;
                if (sum.endpoints)
                {
                    epoch = inlined::epochOf(sum, column);
                    look = inlined::firstLook(sum, column);
                }
                float x[kCopies], post[kCopies], comb[kCopies][kCopies], y[kCopies];
#pragma unroll
                for (unsigned k = 0; k < kCopies; ++k)
                {
                    x[k] = write.trunk[k * width + column];
                    post[k] = write.post[k];
#pragma unroll
                    for (unsigned i = 0; i < kCopies; ++i) comb[i][k] = write.comb[kCopies * i + k];
                }
                if (sum.endpoints) value = inlined::receive(sum, column, value, epoch, &look); // The other half of the FFN, straight from its kernel.
#pragma unroll
                for (unsigned k = 0; k < kCopies; ++k)
                {
                    y[k] = post[k] * value;
#pragma unroll
                    for (unsigned i = 0; i < kCopies; ++i) y[k] = fmaf(comb[i][k], x[i], y[k]);
                    s.stream[k * quarter + q][j] = y[k];
                }
#pragma unroll
                for (unsigned k = 0; k < kCopies; ++k) write.output[k * width + column] = y[k];
                if (work.tape.bank)
                {
                    // The capture keeps every row of a fixed forward: publishDSparkHCTapeColumn() without a skipped row.
                    DSparkHCLaneMean mean{.retained = true};
#pragma unroll
                    for (unsigned k = 0; k < kCopies; ++k) mean(int(k), y[k]);
                    work.tape.bank[(std::size_t(row) * work.tape.layers + work.tape.ordinal) * width + column] = __fdiv_rn(mean.value, float(kCopies));
                }
            }
        }
        else if (const unsigned step = (t - threads / 2u) >> 1; step < steps)
        {
            const unsigned half = (t & 1u) * 4u;
            const float *const from = static_cast<const float *>(work.mix.projections[0].floating) + step * threads + kChains * worker + half;
            float4 w[kCopies];
#pragma unroll
            for (unsigned c = 0; c < kCopies; ++c) w[c] = *reinterpret_cast<const float4 *>(from + std::size_t(c) * kCopies * width);
#pragma unroll
            for (unsigned c = 0; c < kCopies; ++c) *reinterpret_cast<float4 *>(s.weight[step][c] + half) = w[c];
        }
        __syncthreads();
        // ---- eight chains of every mixer and of the RMS
        float *const partial = read.output;
        if (q < kSums)
        {
            float chain = 0.f;
            for (unsigned step = 0; step < steps; ++step)
            {
                const float x = s.stream[step][j];
                chain = fmaf(x, q < kNorm ? s.weight[step][q][j] : x, chain);
            }
            partial[threads * q + kChains * worker + j] = chain;
        }
        grid.sync();
        retireDecodeFFNSum(work.prior, width); // Every worker has its columns.
        // ---- coefficients, by every worker for itself
        float loaded[kSums];
#pragma unroll
        for (unsigned n = 0; n < kSums; ++n) loaded[n] = partial[threads * n + t];
        const float gain = t < threads / 2u && owns ? read.gain[column] : 0.f;
#pragma unroll
        for (unsigned n = 0; n < kSums; ++n) s.fold[n][t] = loaded[n];
        __syncthreads();
        if ((t >> 5) < kSums)
        {
            const float sum = head_row::foldRow(s.fold[t >> 5]);
            if (!(t & 31u)) s.value[t >> 5] = sum;
        }
        __syncthreads();
        if (t < kCopies)
        {
            const float rs = cuda_detail::originalRMSInverse(s.value[kNorm], int(steps * threads), read.normEps);
            s.coefficient[t] = math::sigmoid(s.value[t] * rs * read.scale[0] + read.base[t]) + read.hcEps;
            if (!worker) work.mix.projections[0].output[row * kCopies + t] = s.value[t];
        }
        __syncthreads();
        // ---- collapse of this worker's columns, and the squares of its eight chains
        float hidden = 0.f, square = 0.f;
        if (t < threads / 2u && owns)
        {
#pragma unroll
            for (unsigned k = 0; k < kCopies; ++k) hidden = fmaf(s.coefficient[k], s.stream[k * quarter + q][j], hidden);
            s.hidden[q][j] = hidden;
        }
        __syncthreads();
        if (t < kChains)
            for (unsigned n = 0; n < quarter; ++n) square = fmaf(s.hidden[n][t], s.hidden[n][t], square);
        grid.sync(); // Every worker has read the partial sums.
        if (t < kChains) partial[kChains * worker + t] = square;
        grid.sync();
        s.fold[0][t] = partial[t];
        __syncthreads();
        if (t < 32u)
        {
            const float sum = head_row::foldRow(s.fold[0]);
            if (!t) s.value[0] = sum;
        }
        grid.sync(); // Every worker has read the squares. Now the row itself.
        if (t < threads / 2u && owns)
        {
            const float inverse = cuda_detail::originalRMSInverse(s.value[0], int(width), read.outputEps);
            read.output[column] = hidden * inverse * gain;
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
    bool spread; ///< terminalHeadRow instead of the general program.
};

HeadIngressProgram HeadIngressProgram::prepare(DeviceId device, const HeadIngressBinding &b,
    std::uint64_t generation, NativeCoResidencyReservation reserve)
{
    const auto &h = b.read;
    const auto &w = b.prior.write;
    const int capacity = b.rows.physicalRows();
    const int outputs = b.selectedLength ? 1 : capacity;
    const auto extent = b.rows.captureIdentity();
    if (!device.is_cuda() || capacity <= 0 ||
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
    if (b.prior.sum.endpoints && (b.tape || b.selectedLength))
        throw std::invalid_argument("DeepSeek-V4 terminal head receives a sum only for one fixed decode row");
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
    if (head_row::admits(b, work))
    {
        auto row = Native::prepare(device, reinterpret_cast<const void *>(terminalHeadRow), threads, 0, generation, NativeResidentLaunchPolicy::Cooperative, reserve);
        if (row.maximumGrid() >= head_row::kWorkers * unsigned(capacity)) return HeadIngressProgram(std::make_shared<const Impl>(Impl{work, row, true}));
    }
    auto admission = Native::prepare(device, reinterpret_cast<const void *>(terminalHeadIngress), threads, 0,
        generation, NativeResidentLaunchPolicy::Cooperative, reserve);
    return HeadIngressProgram(std::make_shared<const Impl>(Impl{work, admission, false}));
}

bool HeadIngressProgram::spreadsOneRow() const noexcept { return impl_ && impl_->spread; }

void HeadIngressProgram::record(void *stream, std::uint64_t generation) const
{
    const auto native = static_cast<cudaStream_t>(stream);
    if (!impl_ || !native || native == cudaStreamLegacy || native == cudaStreamPerThread ||
        generation != impl_->admission.generation())
        throw std::invalid_argument("DeepSeek-V4 terminal head requires its prepared stream and generation");
    auto work = impl_->work;
    auto resident = impl_->admission.maximumGrid();
    void *args[]{&work, &resident};
    if (impl_->spread)
    {
        Native::launch(impl_->admission, args, head_row::kWorkers * static_cast<unsigned>(work.rows.physicalRows()), stream, generation);
        return;
    }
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
