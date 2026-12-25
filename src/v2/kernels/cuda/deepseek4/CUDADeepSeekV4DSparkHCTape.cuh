/**
 * @file CUDADeepSeekV4DSparkHCTape.cuh
 * @brief An optional DSpark observation of the original CUDA HC epilogue.
 *
 * The exact and counted primitive and the cooperative resident FFN share
 * the same lane order and retained row address law. The caller retains the
 * original trunk, count, stream, and tape allocation; no state is copied.
 */
#pragma once
#include "CUDADeepSeekV4CountedHC.h"
#include "kernels/deepseek4/CUDADeepSeekV4RowPrimitives.cuh"

#include <limits>
#include <stdexcept>

namespace llaminar2::deepseek4::cuda
{
    /** @brief Trivially copied device argument sealed from the exact host tape span. */
    struct DSparkHCTapeView
    {
        float *bank;
        int retainedRows, layers, ordinal;
    };

    /** @brief Fold original published lanes in order, starting with lane zero (preserving signed zero). */
    struct DSparkHCLaneMean
    {
        bool retained;
        float value = 0.0f;
        /** @brief Consume the next FP32 lane without perturbing the trunk store. */
        __device__ __forceinline__ void operator()(int lane, float y)
        {
            if (retained) value = lane == 0 ? y : __fadd_rn(value, y);
        }
    };


    /** @brief Store original HC bytes, then publish the same column's retained mean if visible. */
    __device__ __forceinline__ void publishDSparkHCTapeColumn(const HCWriteArgs &write, std::size_t row,
        int column, float block, unsigned live, DSparkHCTapeView tape)
    {
        const auto kept = static_cast<unsigned>(tape.retainedRows);
        const auto skip = live > kept ? live - kept : 0u;
        DSparkHCLaneMean mean{.retained = row >= skip};
        cuda_detail::publishHCColumn(write, row, column, block, mean);
        if (mean.retained)
            tape.bank[((row - skip) * tape.layers + tape.ordinal) * write.hidden + column] =
                __fdiv_rn(mean.value, static_cast<float>(write.hc));
    }

    /** @brief Reject an invalid tape before anything is recorded. */
    inline void requireHCTape(bool valid, const char *message)
    {
        if (!valid) throw std::invalid_argument(message);
    }

    /** @brief Cold checked interval for a typed in-place or immutable native operand. */
    inline auto hcInterval(const void *p, std::size_t elements, std::size_t bytesPerElement)
    {
        const auto addr = reinterpret_cast<std::uintptr_t>(p);
        requireHCTape(addr && addr % bytesPerElement == 0 && elements > 0 &&
            elements <= (std::numeric_limits<std::uintptr_t>::max() - addr) / bytesPerElement,
            "DSpark HC tape has an invalid native byte extent");
        return std::pair{addr, addr + elements * bytesPerElement};
    }

    /** @brief Test whether two authenticated half-open native byte ranges can coexist. */
    inline bool disjointHCIntervals(std::pair<std::uintptr_t, std::uintptr_t> a,
        std::pair<std::uintptr_t, std::uintptr_t> b)
    {
        return a.second <= b.first || b.second <= a.first;
    }

    /** @brief Seal the bank's exact stride, disjoint ownership and the original write extent, before recording. */
    inline DSparkHCTapeView sealDSparkHCTape(const HCWriteArgs &args, DSparkHCTape tape)
    {
        const int rows = args.extent.rows;
        requireHCTape(rows > 0 && args.hidden > 0 && args.hc > 0 && args.hc <= 4 &&
            args.trunk == args.output && tape.retainedRows > 0 && tape.retainedRows <= rows &&
            (args.extent.liveRows || tape.retainedRows == rows) && tape.ordinal >= 0 && tape.ordinal < tape.layers,
            "DSpark HC tape requires the original in-place trunk and admitted retention policy");
        const auto cols = static_cast<std::size_t>(rows) * args.hidden;
        const auto blocks = 1u + (cols - 1u) / cuda_detail::kThreads;
        const auto retainedCols = static_cast<std::size_t>(tape.retainedRows) * args.hidden;
        requireHCTape(blocks <= std::numeric_limits<int>::max() && tape.bank.size() / retainedCols == static_cast<std::size_t>(tape.layers) &&
            tape.bank.size() % retainedCols == 0, "DSpark HC tape requires its exact retained row stride and representable CUDA work");
        const auto bank = hcInterval(tape.bank.data(), tape.bank.size(), sizeof(float));
        const auto trunk = hcInterval(args.trunk, cols * args.hc, sizeof(float));
        requireHCTape(disjointHCIntervals(bank, trunk), "DSpark HC tape overlaps its original trunk");
        for (const auto input : {hcInterval(args.block, cols, sizeof(float)),
                 hcInterval(args.post, static_cast<std::size_t>(rows) * args.hc, sizeof(float)),
                 hcInterval(args.comb, static_cast<std::size_t>(rows) * args.hc * args.hc, sizeof(float))})
            requireHCTape(disjointHCIntervals(bank, input) && disjointHCIntervals(trunk, input), "DSpark HC publication overlaps an immutable operand");
        if (args.extent.liveRows)
        {
            const auto count = hcInterval(args.extent.liveRows, 1, sizeof(std::int32_t));
            requireHCTape(disjointHCIntervals(bank, count) && disjointHCIntervals(trunk, count), "DSpark HC publication overlaps the original count");
        }
        return {tape.bank.data(), tape.retainedRows, tape.layers, tape.ordinal};
    }
}
