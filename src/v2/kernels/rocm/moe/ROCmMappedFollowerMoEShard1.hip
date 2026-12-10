/**
 * @file ROCmMappedFollowerMoEShard1.hip
 * @brief Shard 1 of 1-kernel resident ROCm mapped follower megakernel: all IQ1/IQ2/IQ3/IQ4 and mixed pairs.
 */
#include "ROCmMappedFollowerMoEBody.hip.inc"

namespace llaminar2::rocm
{
    const void *fastMappedFollowerMoEShard1Function(
        std::uint32_t gate_mask, std::uint32_t down_mask) noexcept
    {
        using namespace mapped_follower_moe;
        std::uint8_t g = 0u, d = 0u;
        bool exp = false;
        if (decodeFollowerKey(gate_mask, down_mask, g, d, exp) && !exp)
        {
#define LLAMINAR_FOLLOWER_IQ(G, D) \
    if (g == (G) && d == (D)) \
        return reinterpret_cast<const void *>(&fastMappedFollowerMoEKernel<(G), (D)>);

            // IQ4_NL (4) and IQ4_XS source-scale (24) homogeneous & mixed pairs.
            LLAMINAR_FOLLOWER_IQ(4u, 4u)
            LLAMINAR_FOLLOWER_IQ(4u, 7u)
            LLAMINAR_FOLLOWER_IQ(4u, 8u)
            LLAMINAR_FOLLOWER_IQ(4u, 19u)
            LLAMINAR_FOLLOWER_IQ(24u, 24u)
            LLAMINAR_FOLLOWER_IQ(24u, 4u)
            LLAMINAR_FOLLOWER_IQ(24u, 6u)
            LLAMINAR_FOLLOWER_IQ(24u, 7u)
            LLAMINAR_FOLLOWER_IQ(24u, 8u)
            LLAMINAR_FOLLOWER_IQ(24u, 19u)

            // All 7 IQ1/IQ2/IQ3 grid codebooks (homogeneous + all Unsloth QFN mixed pairs).
            LLAMINAR_FOLLOWER_IQ(11u, 11u)
            LLAMINAR_FOLLOWER_IQ(12u, 12u)
            LLAMINAR_FOLLOWER_IQ(13u, 13u)
            LLAMINAR_FOLLOWER_IQ(14u, 14u)
            LLAMINAR_FOLLOWER_IQ(15u, 15u)
            LLAMINAR_FOLLOWER_IQ(16u, 16u)
            LLAMINAR_FOLLOWER_IQ(17u, 17u)
            LLAMINAR_FOLLOWER_IQ(11u, 5u)
            LLAMINAR_FOLLOWER_IQ(11u, 8u)
            LLAMINAR_FOLLOWER_IQ(12u, 4u)
            LLAMINAR_FOLLOWER_IQ(12u, 6u)
            LLAMINAR_FOLLOWER_IQ(12u, kNativeQuantisedQ2_0Codebook)
            LLAMINAR_FOLLOWER_IQ(13u, 4u)
            LLAMINAR_FOLLOWER_IQ(13u, 5u)
            LLAMINAR_FOLLOWER_IQ(13u, 6u)
            LLAMINAR_FOLLOWER_IQ(13u, 8u)
            LLAMINAR_FOLLOWER_IQ(13u, kNativeQuantisedQ2_0Codebook)
            LLAMINAR_FOLLOWER_IQ(14u, kNativeQuantisedQ2_0Codebook)
            LLAMINAR_FOLLOWER_IQ(15u, 4u)
            LLAMINAR_FOLLOWER_IQ(15u, kNativeQuantisedQ2_0Codebook)

#undef LLAMINAR_FOLLOWER_IQ
        }

        // UD-IQ1_S split Gate=IQ2_S (13) / Up=IQ2_XXS (15) with Down=Q2_0 (26).
        constexpr std::uint32_t kSplitIq2sIq2xxs = (std::uint32_t{1} << 13u) | (std::uint32_t{1} << 15u);
        constexpr std::uint32_t kQ2_0Mask = std::uint32_t{1} << kNativeQuantisedQ2_0Codebook;
        if (gate_mask == kSplitIq2sIq2xxs && down_mask == kQ2_0Mask)
            return reinterpret_cast<const void *>(
                &fastMappedFollowerMoEKernel<13u, kNativeQuantisedQ2_0Codebook, 15u>);

        return nullptr;
    }

    const void *fastMappedFollowerMoECompatFunction() noexcept
    {
        using namespace mapped_follower_moe;
        return reinterpret_cast<const void *>(
            &fastMappedFollowerMoEKernel<kFastDynamicCodebook, kFastDynamicCodebook, kFastDynamicCodebook>);
    }

} // namespace llaminar2::rocm
