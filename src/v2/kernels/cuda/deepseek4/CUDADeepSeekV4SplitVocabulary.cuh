/**
 * @file CUDADeepSeekV4SplitVocabulary.cuh
 * @brief The best token of a vocabulary whose columns the participants share.
 */
#pragma once
#include "kernels/cuda/ops/CUDAInlineRankSum.cuh"
#include "kernels/cuda/ops/CUDASamplingCommon.cuh"

namespace llaminar2::deepseek4
{
/**
 * @brief One exchange over the communicator: word 2r holds the best logit of participant r, word 2r + 1 its token, an exact float. Everybody else adds zero.
 *
 * Called by all threads of one block. Every participant must call it at the same place of its graph.
 * @param own Best column of this participant, valid in thread 0.
 * @param all Shared scratch, two words per participant. @return The best column of all, in thread 0: the lowest identifier among equal logits.
 */
__device__ __forceinline__ CudaArgmaxPair bestOfParticipants(const PeerPushBinding &peer, CudaArgmaxPair own, float *all)
{
    namespace inlined = ::llaminar2::cuda::inline_rank_sum;
    const unsigned t = threadIdx.x, members = peer.layout.participants, words = 2u * members;
    if (!t)
    {
        all[0] = own.value;
        all[1] = static_cast<float>(own.index);
    }
    __syncthreads();
    const float mine = t < words && t / 2u == unsigned(peer.rank) ? all[t & 1u] : 0.f;
    __syncthreads(); // The answers overwrite the two words.
    if (t < words)
    {
        const unsigned epoch = inlined::epochOf(peer, t);
        inlined::send(peer, t, mine, epoch);
        all[t] = inlined::receive(peer, t, mine, epoch);
    }
    __syncthreads();
    inlined::retire(peer, words);
    CudaArgmaxPair best{-FLT_MAX, INT_MAX};
    if (!t)
        for (unsigned r = 0; r < members; ++r)
            if (argmax_better(all[2u * r], static_cast<int>(all[2u * r + 1u]), best.value, best.index)) best = {all[2u * r], static_cast<int>(all[2u * r + 1u])};
    return best;
}
} // namespace llaminar2::deepseek4
