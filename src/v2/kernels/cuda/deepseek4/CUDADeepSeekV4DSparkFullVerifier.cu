/** @file CUDADeepSeekV4DSparkFullVerifier.cu
 * @brief Verification of proposals under a target law without top-k, one block per decision.
 */
#include "kernels/cuda/ops/CUDAFullVocabularySampler.cuh"
#include "backends/ExplicitGPUStream.h"
#include "kernels/deepseek4/DeepSeekV4DSparkFullVerifier.h"
#include "kernels/deepseek4/DeepSeekV4DSparkVerifierRandom.h"
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace llaminar2::deepseek4
{
namespace
{
/** @brief Blocks below width draw the possible next token of their row, the others compare a proposal. */
template <bool WithHistory>
__global__ __launch_bounds__(full_vocabulary::kThreads) void verifyFullVocabulary(const __grid_constant__ DSparkFullVerifyArgs a)
{
    __shared__ full_vocabulary::Scratch scratch;
    const int block = static_cast<int>(blockIdx.x), row = block < a.width ? block : block - a.width;
    const bool compare = block >= a.width;
    const int frontier = *a.frontier, proposal = compare ? a.input[row + 1] : -1;
    if (frontier < 0 || (compare && (proposal < 0 || proposal >= a.vocab))) __trap();
    const auto draws = dsparkVerifierDraws(*a.seed, frontier, row);
    const full_vocabulary::Law law{a.logits + static_cast<std::size_t>(row) * a.vocab, a.vocab, row, a.temperature, a.topP, {a.penalties.counts, a.penalties.policy, a.input}};
    const auto verdict = full_vocabulary::decide<WithHistory>(law, proposal,
        {draws.accept, compare ? draws.residual : dsparkVerifierUniform(*a.seed, frontier + row, DSparkVerifierDrawPurpose::BoundarySample)}, scratch);
    if (threadIdx.x) return;
    if (!compare)
    {
        a.next[row] = verdict.token;
        a.mass[row] = 1.f;
    }
    else if (verdict.token < 0) a.decisions[row] = {};
    else a.decisions[row] = {verdict.accepted ? DSparkVerificationDecision::Accepted : DSparkVerificationDecision::Corrected, verdict.token, verdict.probability};
}
}

void runCUDADeepSeekV4DSparkFullVerifier(const DSparkFullVerifyArgs &a, void *stream)
{
    const auto native = reinterpret_cast<cudaStream_t>(ExplicitGPUStream(stream).get());
    if (!a.logits || a.width <= 0 || a.vocab <= 0 || a.vocab > full_vocabulary::kMaxVocabulary || !(a.temperature > 0.f) || !(a.topP > 0.f && a.topP <= 1.f) ||
        !a.seed || !a.frontier || !a.next || !a.mass || !a.input || (a.width > 1 && !a.decisions) || !a.penalties.counts != !a.penalties.policy)
        throw std::invalid_argument("DeepSeek-V4 verification without top-k lost an operand");
    if (a.penalties.bound()) verifyFullVocabulary<true><<<2 * a.width - 1, full_vocabulary::kThreads, 0, native>>>(a);
    else verifyFullVocabulary<false><<<2 * a.width - 1, full_vocabulary::kThreads, 0, native>>>(a);
    if (const auto status = cudaGetLastError(); status != cudaSuccess)
        throw std::runtime_error(std::string("DeepSeek-V4 verification without top-k did not launch: ") + cudaGetErrorString(status));
}
}
