/** @file CUDADeepSeekV4GroupedBF16PostSizing.cuh
 * @brief Live sizing shared by the grouped work guard and its selector edges only.
 *
 * The original 256-lane counted post types and sizing stay untouched. This
 * member uses the same checked device row source and loaded resident cap but
 * has 384 output scatter lanes. The cold grouped admission guarantees a
 * dense shared expert and rules out the verifier/hosted argument variants.
 */
#pragma once

namespace llaminar2::deepseek4::cuda::post_attention
{
    [[nodiscard]] __device__ inline unsigned groupedBF16PostBlocks(
        const NativePrefillPostArguments &args, unsigned rows, unsigned resident)
    {
        const auto &a = args.compute;
        const auto prefix = prefillBF16PostAttentionPrefixWork(a.prefix, rows, true);
        const auto columns = static_cast<std::size_t>(rows) * a.scatter.width;
        const auto scatter = columns / kGroupedBF16PostThreads + (columns % kGroupedBF16PostThreads != 0u);
        auto useful = prefix > scatter ? prefix : scatter;
        const auto first = wave::residentProjectionWavePeak(a.shared.gateUp, rows);
        const auto second = wave::residentProjectionWavePeak(a.shared.down, rows);
        const auto shared = first > second ? first : second;
        if (shared > useful) useful = shared;
        return useful < resident ? static_cast<unsigned>(useful) : resident;
    }
}
