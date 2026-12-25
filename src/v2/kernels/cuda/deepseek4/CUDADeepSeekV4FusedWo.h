#pragma once
/** @file CUDADeepSeekV4FusedWo.h
 * @brief Participant-local compressed sparse finish and Hopper Wo projection code boundary.
 */
#include "CUDADeepSeekV4NativeAttention.h"
#include "CUDADeepSeekV4PrefillOutputSplit.h"
#include "kernels/deepseek4/DeepSeekV4FusedWoAOperandLayout.h"

namespace llaminar2::deepseek4::cuda::split_output
{
    /** @brief Fixed capture operands held by their original activation/workspace owners.
     * Wo-a's BF16 plane is backed by the attention tensor, not the serial
     * launch scratch that still contains live decoded KV during sparse reads. */
    struct FusedWoArguments
    {
        SparseAttentionArgs sparse;
        union SparseScratch
        {
            struct Window {} window;
            NativeDecodedKVBinding decoded;
        } scratch; ///< Active member is selected by the admitted kernel entry.
        Arguments output;
        FusedWoAOperandLayout stripeLayout;
        std::uint16_t *stripeActivation;
        unsigned resident;
    };

    inline constexpr unsigned kFusedWoSharedBaseAlignment = 1024;
    inline constexpr unsigned kFusedWoDynamicShared = kDynamicShared + kFusedWoSharedBaseAlignment - 1;

    /** @brief Immutable mapping of the input image to the fused sparse reader. */
    enum class FusedWoMember : std::uint8_t { Window, Decoded, Transposed };
    /** @brief Exact Hopper kernel handle with the shared bank admitted before capture. */
    [[nodiscard]] const void *prepareFusedWoEntry(FusedWoMember member);
}
