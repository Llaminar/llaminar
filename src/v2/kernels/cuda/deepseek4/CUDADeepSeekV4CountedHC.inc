/**
 * @file CUDADeepSeekV4CountedHC.inc
 * @brief Bind original HC kernel entrypoints to the counted recording contract.
 *
 * Included after the CUDA DeepSeek-V4 primitives to borrow their exact
 * arithmetic and resource shape. No independent execution mode is created.
 */
#include "CUDADeepSeekV4CountedHC.h"
#include "CUDADeepSeekV4CountedHC.cuh"

namespace llaminar2::deepseek4::cuda
{
    namespace
    {
    /** @brief Kernel image borrows all original in-place writer operands, adding only one bank slice. */
    struct DSparkHCWork : HCWriteArgs
    {
        float *bank;
        int retainedRows, layers, ordinal;
    };

    /** @brief Fold original published lanes in order, starting with lane zero (preserving signed zero). */
    struct DSparkHCLaneMean
    {
        bool retained;
        float value = 0.0f;
        __device__ __forceinline__ void operator()(int lane, float y)
        {
            if (retained) value = lane == 0 ? y : __fadd_rn(value, y);
        }
    };

    /** @brief Write all original trunk columns and only the retained DSpark rows. */
    template<bool Counted>
    __global__ __launch_bounds__(cuda_detail::kThreads) void publishDSparkHCWrite(DSparkHCWork a)
    {
        const int live = Counted ? *a.extent.liveRows : a.extent.rows;
        if (live <= 0 || live > a.extent.rows) __trap();
        const auto width = static_cast<std::size_t>(a.hidden);
        const auto cells = static_cast<std::size_t>(live) * width;
        if (gridDim.x != (cells + cuda_detail::kThreads - 1) / cuda_detail::kThreads) __trap();
        const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= cells) return; // Final partial CTA only.
        const auto row = i / width;
        const int column = static_cast<int>(i % width);
        const auto skip = static_cast<std::size_t>(live > a.retainedRows ? live - a.retainedRows : 0);
        DSparkHCLaneMean mean{.retained = row >= skip};
        cuda_detail::publishHCColumn(a, row, column, a.block[i], mean);
        if (mean.retained)
            a.bank[((row - skip) * a.layers + a.ordinal) * width + column] = __fdiv_rn(mean.value, static_cast<float>(a.hc));
    }

    /** @brief Cold checked interval for a typed in-place or immutable native operand. */
    auto hcInterval(const void *p, std::size_t elements, std::size_t bytesPerElement)
    {
        const auto addr = reinterpret_cast<std::uintptr_t>(p);
        cuda_detail::require(addr && addr % bytesPerElement == 0 && elements > 0 &&
            elements <= (std::numeric_limits<std::uintptr_t>::max() - addr) / bytesPerElement,
            "DSpark HC tape has an invalid native byte extent");
        return std::pair{addr, addr + elements * bytesPerElement};
    }
    }

    void recordCountedHCRead(const HCReadArgs &args, void *stream)
    {
        cuda_detail::require(args.trunk && args.mixes && args.scale && args.base && args.output &&
            args.hc > 0 && args.hc <= 4 && (args.head || (args.post && args.comb)), "counted HC read operands");
        recordCountedHC(static_cast<cudaStream_t>(stream), reinterpret_cast<const void *>(&cuda_detail::hcReadKernel<true>),
            args, cuda_detail::kThreads, CountedHCWork::RowCTA);
    }

    void recordCountedHCWrite(const HCWriteArgs &args, void *stream)
    {
        cuda_detail::require(args.block && args.post && args.comb && args.trunk && args.output &&
            args.hc > 0 && args.hc <= 4, "counted HC write operands");
        recordCountedHC(static_cast<cudaStream_t>(stream), reinterpret_cast<const void *>(&cuda_detail::hcWriteKernel<true>),
            args, cuda_detail::kThreads, CountedHCWork::HiddenColumns);
    }

    void recordDSparkHCWrite(const HCWriteArgs &args, DSparkHCTape tape, void *stream)
    {
        const auto native = cuda_detail::explicitStream(stream);
        const int rows = args.extent.rows;
        cuda_detail::require(rows > 0 && args.hidden > 0 && args.hc > 0 && args.hc <= 4 &&
            args.trunk == args.output && tape.retainedRows > 0 && tape.retainedRows <= rows &&
            (args.extent.liveRows || tape.retainedRows == rows) && tape.ordinal >= 0 && tape.ordinal < tape.layers,
            "DSpark HC tape requires the original in-place trunk and admitted retention policy");
        const auto cols = static_cast<std::size_t>(rows) * args.hidden;
        const auto blocks = 1u + (cols - 1u) / cuda_detail::kThreads;
        const auto retainedCols = static_cast<std::size_t>(tape.retainedRows) * args.hidden;
        cuda_detail::require(blocks <= std::numeric_limits<int>::max() && tape.bank.size() / retainedCols == static_cast<std::size_t>(tape.layers) &&
            tape.bank.size() % retainedCols == 0, "DSpark HC tape requires its exact retained row stride and representable CUDA work");
        const auto bank = hcInterval(tape.bank.data(), tape.bank.size(), sizeof(float));
        const auto trunk = hcInterval(args.trunk, cols * args.hc, sizeof(float));
        const auto disjoint = [](auto a, auto b) { return a.second <= b.first || b.second <= a.first; };
        cuda_detail::require(disjoint(bank, trunk), "DSpark HC tape overlaps its original trunk");
        for (const auto input : {hcInterval(args.block, cols, sizeof(float)),
                 hcInterval(args.post, static_cast<std::size_t>(rows) * args.hc, sizeof(float)),
                 hcInterval(args.comb, static_cast<std::size_t>(rows) * args.hc * args.hc, sizeof(float))})
            cuda_detail::require(disjoint(bank, input) && disjoint(trunk, input), "DSpark HC publication overlaps an immutable operand");
        if (args.extent.liveRows)
        {
            const auto count = hcInterval(args.extent.liveRows, 1, sizeof(std::int32_t));
            cuda_detail::require(disjoint(bank, count) && disjoint(trunk, count), "DSpark HC publication overlaps the original count");
        }
        const DSparkHCWork work{args, tape.bank.data(), tape.retainedRows, tape.layers, tape.ordinal};
        if (args.extent.liveRows)
            return recordCountedHC(native, reinterpret_cast<const void *>(&publishDSparkHCWrite<true>), work,
                cuda_detail::kThreads, CountedHCWork::HiddenColumns);
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(native, &capture) != cudaSuccess || capture != cudaStreamCaptureStatusActive)
            throw std::invalid_argument("DeepSeek-V4 exact DSpark HC tape requires the original active CUDA recording");
        publishDSparkHCWrite<false><<<static_cast<unsigned>(blocks), cuda_detail::kThreads, 0, native>>>(work);
        cuda_detail::checkLaunch("DSpark exact HC tape");
    }

    void recordCountedHCExpand(const HCExpandArgs &args, void *stream)
    {
        cuda_detail::require(args.input && args.output && args.input != args.output &&
            args.hc > 0 && args.hc <= 4, "counted HC expand operands");
        recordCountedHC(static_cast<cudaStream_t>(stream), reinterpret_cast<const void *>(&cuda_detail::hcExpandKernel<true>),
            args, cuda_detail::kThreads, CountedHCWork::HiddenColumns);
    }
}
