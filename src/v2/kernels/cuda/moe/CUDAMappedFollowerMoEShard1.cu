/**
 * @file CUDAMappedFollowerMoEShard1.cu
 * @brief Shard 1 of resident CUDA mapped follower megakernel: all IQ1/IQ2/IQ3/IQ4 and Unsloth QFN mixed/split pairs.
 */
#include "kernels/cuda/moe/CUDAMappedFollowerMoEBody.cuh"

namespace llaminar2::cuda::mapped_follower_moe
{
    const void *cudaMappedFollowerMoEShard1Function(
        std::uint32_t gate_mask, std::uint32_t down_mask) noexcept
    {
        using namespace detail;
        std::uint8_t g = 0u;
        std::uint8_t d = 0u;
        if (extractSingleCodebookBit(gate_mask, g) && extractSingleCodebookBit(down_mask, d))
        {
#define LLAMINAR_CUDA_FOLLOWER_IQ(G, D) \
    if (g == (G) && d == (D))           \
        return reinterpret_cast<const void *>(&cudaMappedFollowerMoEKernel<(G), (D)>);

            // IQ4_NL (4) and IQ4_XS source-scale (24) homogeneous & mixed pairs.
            LLAMINAR_CUDA_FOLLOWER_IQ(4u, 4u)
            LLAMINAR_CUDA_FOLLOWER_IQ(4u, 7u)
            LLAMINAR_CUDA_FOLLOWER_IQ(4u, 8u)
            LLAMINAR_CUDA_FOLLOWER_IQ(4u, 19u)
            LLAMINAR_CUDA_FOLLOWER_IQ(24u, 24u)
            LLAMINAR_CUDA_FOLLOWER_IQ(24u, 4u)
            LLAMINAR_CUDA_FOLLOWER_IQ(24u, 6u)
            LLAMINAR_CUDA_FOLLOWER_IQ(24u, 7u)
            LLAMINAR_CUDA_FOLLOWER_IQ(24u, 8u)
            LLAMINAR_CUDA_FOLLOWER_IQ(24u, 19u)

            // All 7 IQ1/IQ2/IQ3 grid codebooks (homogeneous + all Unsloth QFN mixed pairs).
            LLAMINAR_CUDA_FOLLOWER_IQ(11u, 11u)
            LLAMINAR_CUDA_FOLLOWER_IQ(12u, 12u)
            LLAMINAR_CUDA_FOLLOWER_IQ(13u, 13u)
            LLAMINAR_CUDA_FOLLOWER_IQ(14u, 14u)
            LLAMINAR_CUDA_FOLLOWER_IQ(15u, 15u)
            LLAMINAR_CUDA_FOLLOWER_IQ(16u, 16u)
            LLAMINAR_CUDA_FOLLOWER_IQ(17u, 17u)
            LLAMINAR_CUDA_FOLLOWER_IQ(11u, 5u)
            LLAMINAR_CUDA_FOLLOWER_IQ(11u, 8u)
            LLAMINAR_CUDA_FOLLOWER_IQ(12u, 4u)
            LLAMINAR_CUDA_FOLLOWER_IQ(12u, 6u)
            LLAMINAR_CUDA_FOLLOWER_IQ(12u, kNativeQuantisedQ2_0Codebook)
            LLAMINAR_CUDA_FOLLOWER_IQ(13u, 4u)
            LLAMINAR_CUDA_FOLLOWER_IQ(13u, 5u)
            LLAMINAR_CUDA_FOLLOWER_IQ(13u, 6u)
            LLAMINAR_CUDA_FOLLOWER_IQ(13u, 8u)
            LLAMINAR_CUDA_FOLLOWER_IQ(13u, kNativeQuantisedQ2_0Codebook)
            LLAMINAR_CUDA_FOLLOWER_IQ(14u, kNativeQuantisedQ2_0Codebook)
            LLAMINAR_CUDA_FOLLOWER_IQ(15u, 4u)
            LLAMINAR_CUDA_FOLLOWER_IQ(15u, kNativeQuantisedQ2_0Codebook)

#undef LLAMINAR_CUDA_FOLLOWER_IQ
        }

        // UD-IQ1_S split Gate=IQ2_S (13) / Up=IQ2_XXS (15) with Down=Q2_0 (26).
        constexpr std::uint32_t kSplitIq2sIq2xxs = (std::uint32_t{1} << 13u) | (std::uint32_t{1} << 15u);
        constexpr std::uint32_t kQ2_0Mask = std::uint32_t{1} << kNativeQuantisedQ2_0Codebook;
        if (gate_mask == kSplitIq2sIq2xxs && down_mask == kQ2_0Mask)
        {
            return reinterpret_cast<const void *>(
                &cudaMappedFollowerMoEKernel<13u, kNativeQuantisedQ2_0Codebook, 15u>);
        }

        return nullptr;
    }

} // namespace llaminar2::cuda::mapped_follower_moe
