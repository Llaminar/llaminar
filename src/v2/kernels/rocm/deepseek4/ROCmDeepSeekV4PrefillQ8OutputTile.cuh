/**
 * @file ROCmDeepSeekV4PrefillQ8OutputTile.cuh
 * @brief Double-buffer native Q8_0 weight reads inside the resident prefill output stripe (HIP).
 *
 * Retain the original activation bytes, lane-local ascending K terms, exactly
 * rounded q*x operand, FMA, and XOR fold. Only the time of the packed load
 * changes. The two CTA-local slabs overlap the next exact K tile with the
 * current tile's arithmetic; neither speculation nor unused row/output/matrix
 * backing is read. No grid boundary, external workspace or child launch is added.
 * gfx906 has no cp.async: the same schedule stages the same packed bytes with
 * plain aligned shared stores.
 */
#pragma once


namespace llaminar2::deepseek4::rocm::post_attention
{
    /** @brief The 16-byte transfer unit divides the full 256-K native Q8_0 stripe. */
    struct PrefillQ8OutputTileScratch
    {
        static constexpr unsigned kColumns = rocm_detail::kProjectionColumns;
        static constexpr unsigned kBytes = (kColumns / 32u) * math::kQ8BlockBytes;
        static constexpr unsigned kCopiesPerOutput = kBytes / 16u;
        static_assert(kColumns % 32u == 0 && kBytes % 16u == 0);
        alignas(16) std::uint8_t packed[2][rocm_detail::kProjectionOutputsPerCTA][kBytes];
    };

    /** @brief Authenticate the complete aligned packed tile family during preparation (HIP view). */
    inline bool admitsPipelinedQ8PrefillOutput(const GroupedProjectionArgs &a) noexcept
    {
        return a.format == WeightFormat::Q8_0 && a.groupWidth % PrefillQ8OutputTileScratch::kColumns == 0 &&
               reinterpret_cast<std::uintptr_t>(a.weight) % 16u == 0;
    }

    /** @brief Submit the next exact packed tile to the currently unowned half (plain shared staging). */
    __device__ __forceinline__ void stagePrefillQ8OutputWeights(std::uint8_t *destination,
        const std::uint8_t *matrix, std::size_t stride, unsigned liveOutputs, unsigned k0)
    {
        using S = PrefillQ8OutputTileScratch;
        const auto first = matrix + (k0 / 32u) * math::kQ8BlockBytes;
        for (auto work = threadIdx.x; work < liveOutputs * S::kCopiesPerOutput; work += blockDim.x)
        {
            const auto o = work / S::kCopiesPerOutput;
            const auto segment = 16u * (work % S::kCopiesPerOutput);
            // gfx906 has no cp.async; the staged copy is a plain aligned
            // 16-byte shared store, preserving the exact packed bytes and the
            // two-half schedule without reading any unused backing.
            for (int b = 0; b < 16; ++b)
                destination[16u * work + b] = first[o * stride + segment + b];
        }
    }

    /**
     * @brief Publish the original live grouped projection tile with staged packed weights.
     * @param a Typed original Q8_0 grouped projection operands.
     * @param outputTile Flat index in the live group/output roster.
     * @param r0 First physical live input row for this CTA.
     * @param rows Exact positive live row count (at most the original row tile).
     * @param x Shared FP32 activation stripe, reused only after all readers join.
     * @param weights The two exact-size Q8_0 staging halves for this CTA.
     */
    __device__ __forceinline__ void executePipelinedQ8PrefillOutputTile(const GroupedProjectionArgs &a,
        unsigned outputTile, unsigned r0, unsigned rows,
        float (&x)[rocm_detail::kProjectionRowTile][rocm_detail::kProjectionColumns],
        PrefillQ8OutputTileScratch &weights)
    {
        using S = PrefillQ8OutputTileScratch;
        constexpr unsigned kOutputs = rocm_detail::kProjectionOutputsPerCTA;
        constexpr unsigned kPerWarp = rocm_detail::kProjectionOutputsPerWarp;
        constexpr unsigned kRows = rocm_detail::kProjectionRowTile;
        const unsigned totalK = a.groupWidth;
        const unsigned tiles = (static_cast<unsigned>(a.rank) + kOutputs - 1) / kOutputs;
        const unsigned group = outputTile / tiles;
        const unsigned o0 = (outputTile % tiles) * kOutputs;
        const unsigned n = min(kOutputs, static_cast<unsigned>(a.rank) - o0);
        const std::size_t out0 = static_cast<std::size_t>(group) * a.rank + o0;
        const std::size_t stride = (totalK / 32u) * math::kQ8BlockBytes;
        const auto *const matrix = static_cast<const std::uint8_t *>(a.weight) + out0 * stride;
        const unsigned warp = threadIdx.x / 32u, lane = threadIdx.x % 32u;
        float acc[kPerWarp][kRows]{};

        stagePrefillQ8OutputWeights(&weights.packed[0][0][0], matrix, stride, n, 0u);
        for (unsigned k0 = 0, bank = 0; k0 < totalK; k0 += S::kColumns, bank ^= 1u)
        {
            __syncthreads(); // Every staged byte of this half is visible before any warp reads it.
            if (k0 + S::kColumns < totalK)
                stagePrefillQ8OutputWeights(&weights.packed[bank ^ 1u][0][0], matrix, stride, n, k0 + S::kColumns);
            for (auto i = threadIdx.x; i < rows * S::kColumns; i += blockDim.x)
            {
                const unsigned row = i / S::kColumns, col = i % S::kColumns;
                x[row][col] = a.input[((static_cast<std::size_t>(r0) + row) * a.groups + group) * totalK + k0 + col];
            }
            __syncthreads();
#pragma unroll
            for (unsigned j = 0; j < kPerWarp; ++j)
            {
                const unsigned o = warp * kPerWarp + j;
                if (o >= n) break;
                const auto *const weight = weights.packed[bank][o];
                for (unsigned k = 0; k < S::kColumns; k += 32u)
                {
                    const auto *const b = weight + (k / 32u) * math::kQ8BlockBytes;
                    const float d = math::halfToFloat(static_cast<std::uint16_t>(b[0] | (b[1] << 8)));
                    const float q = static_cast<float>(static_cast<std::int8_t>(b[2 + lane]));
#pragma unroll
                    for (unsigned row = 0; row < kRows; ++row)
                        if (row < rows) acc[j][row] = fmaf(d, q * x[row][k + lane], acc[j][row]);
                }
            }
            __syncthreads(); // All reads of this half and x precede any reuse.
        }
#pragma unroll
        for (unsigned j = 0; j < kPerWarp; ++j)
        {
            const unsigned o = warp * kPerWarp + j;
#pragma unroll
            for (unsigned row = 0; row < kRows; ++row)
            {
                const float sum = rocm_detail::warpSum(acc[j][row]);
                if (lane == 0u && o < n && row < rows)
                    a.output[(static_cast<std::size_t>(r0) + row) * a.groups * a.rank + out0 + o] = sum;
            }
        }
    }
} // namespace llaminar2::deepseek4::rocm::post_attention
