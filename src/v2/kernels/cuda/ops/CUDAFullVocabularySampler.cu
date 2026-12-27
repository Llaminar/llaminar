/** @file CUDAFullVocabularySampler.cu
 * @brief Captured draw of one token from a complete vocabulary row, for requests without top-k.
 */
#include "CUDAFullVocabularySampler.cuh"
#include "kernels/common/FullVocabularySampling.h"
#include <cuda_runtime.h>
#include <cstdio>

namespace llaminar2
{
namespace
{
    /** @brief One block evaluates the row. A request without a seed yields token -1, which publication rejects. */
    template <bool WithHistory>
    __global__ __launch_bounds__(full_vocabulary::kThreads) void sampleFullVocabularyKernel(const __grid_constant__ FullVocabularySampleArgs a)
    {
        __shared__ full_vocabulary::Scratch scratch;
        const std::uint64_t seed = *a.seed;
        const float draw = sampling_math::mtp_spec_threshold_from_seed(seed, *a.position + a.positionOffset, 0 /* MTPSpecStochasticDrawPurpose::Sample */);
        const auto verdict = full_vocabulary::decide<WithHistory>({a.logits, a.vocab, 0, a.temperature, a.topP, {a.penaltyCounts, a.penaltyPolicy, nullptr}}, -1,
            {0.f, draw}, scratch);
        if (!threadIdx.x) *a.token = seed ? verdict.token : -1;
    }
}

bool cudaOps_sample_full_vocabulary_f32(const FullVocabularySampleArgs &a, int device, void *stream)
{
    if (!a.valid() || a.vocab > full_vocabulary::kMaxVocabulary || !stream || cudaSetDevice(device) != cudaSuccess) return false;
    const auto native = static_cast<cudaStream_t>(stream);
    if (a.penaltyPolicy) sampleFullVocabularyKernel<true><<<1, full_vocabulary::kThreads, 0, native>>>(a);
    else sampleFullVocabularyKernel<false><<<1, full_vocabulary::kThreads, 0, native>>>(a);
    if (const auto status = cudaGetLastError(); status != cudaSuccess)
    {
        std::fprintf(stderr, "CUDA full-vocabulary sampling launch failed: %s\n", cudaGetErrorString(status));
        return false;
    }
    return true;
}
}
