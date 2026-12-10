/**
 * @file ROCmMappedFollowerMoEGroupedShard1.hip
 * @brief Shard 1 of grouped M=2..16 resident ROCm mapped follower megakernel:
 *        all IQ1/IQ2/IQ3/IQ4 codebooks, Unsloth mixed pairs, and dynamic compat fallback.
 */
#include "ROCmMappedFollowerMoEGroupedBody.hip.inc"
#include "ROCmMappedFollowerMoEPrefillBody.hip.inc"

namespace llaminar2::rocm
{
    const void *fastMappedFollowerMoEGroupedShard1Function(
        std::uint32_t gate_mask, std::uint32_t down_mask) noexcept
    {
        using namespace mapped_follower_moe;
        using namespace mapped_follower_moe_grouped;
        std::uint8_t g = 0u, d = 0u;
        bool exp = false;
        if (decodeFollowerKey(gate_mask, down_mask, g, d, exp))
        {
#define LLAMINAR_GFOLLOWER_IQ(G, D, EXP) \
    if (g == (G) && d == (D) && exp == (EXP)) \
        return reinterpret_cast<const void *>(&fastMappedFollowerMoEGroupedKernel<(G), (D), (EXP)>);

            // IQ4_NL (4) and IQ4_XS source-scale (24) homogeneous & mixed pairs.
            LLAMINAR_GFOLLOWER_IQ(4u, 4u, false)
            LLAMINAR_GFOLLOWER_IQ(4u, 4u, true)
            LLAMINAR_GFOLLOWER_IQ(4u, 7u, false)
            LLAMINAR_GFOLLOWER_IQ(4u, 8u, false)
            LLAMINAR_GFOLLOWER_IQ(4u, 19u, false)
            LLAMINAR_GFOLLOWER_IQ(24u, 24u, false)
            LLAMINAR_GFOLLOWER_IQ(24u, 24u, true)
            LLAMINAR_GFOLLOWER_IQ(24u, 4u, false)
            LLAMINAR_GFOLLOWER_IQ(24u, 6u, false)
            LLAMINAR_GFOLLOWER_IQ(24u, 7u, false)
            LLAMINAR_GFOLLOWER_IQ(24u, 8u, false)
            LLAMINAR_GFOLLOWER_IQ(24u, 19u, false)

            // All 7 IQ1/IQ2/IQ3 grid codebooks (homogeneous + all Unsloth QFN mixed pairs).
            LLAMINAR_GFOLLOWER_IQ(11u, 11u, false)
            LLAMINAR_GFOLLOWER_IQ(12u, 12u, false)
            LLAMINAR_GFOLLOWER_IQ(13u, 13u, false)
            LLAMINAR_GFOLLOWER_IQ(14u, 14u, false)
            LLAMINAR_GFOLLOWER_IQ(15u, 15u, false)
            LLAMINAR_GFOLLOWER_IQ(16u, 16u, false)
            LLAMINAR_GFOLLOWER_IQ(16u, 16u, true)
            LLAMINAR_GFOLLOWER_IQ(17u, 17u, false)
            LLAMINAR_GFOLLOWER_IQ(11u, 5u, false)
            LLAMINAR_GFOLLOWER_IQ(11u, 8u, false)
            LLAMINAR_GFOLLOWER_IQ(12u, 4u, false)
            LLAMINAR_GFOLLOWER_IQ(12u, 6u, false)
            LLAMINAR_GFOLLOWER_IQ(12u, kNativeQuantisedQ2_0Codebook, false)
            LLAMINAR_GFOLLOWER_IQ(13u, 4u, false)
            LLAMINAR_GFOLLOWER_IQ(13u, 5u, false)
            LLAMINAR_GFOLLOWER_IQ(13u, 6u, false)
            LLAMINAR_GFOLLOWER_IQ(13u, 8u, false)
            LLAMINAR_GFOLLOWER_IQ(13u, kNativeQuantisedQ2_0Codebook, false)
            LLAMINAR_GFOLLOWER_IQ(14u, kNativeQuantisedQ2_0Codebook, false)
            LLAMINAR_GFOLLOWER_IQ(15u, 4u, false)
            LLAMINAR_GFOLLOWER_IQ(15u, kNativeQuantisedQ2_0Codebook, false)

#undef LLAMINAR_GFOLLOWER_IQ
        }

        // UD-IQ1_S split Gate=IQ2_S (13) / Up=IQ2_XXS (15) with Down=Q2_0 (26).
        constexpr std::uint32_t kSplitIq2sIq2xxs = (std::uint32_t{1} << 13u) | (std::uint32_t{1} << 15u);
        constexpr std::uint32_t kQ2_0Mask = std::uint32_t{1} << kNativeQuantisedQ2_0Codebook;
        if (gate_mask == kSplitIq2sIq2xxs && down_mask == kQ2_0Mask)
            return reinterpret_cast<const void *>(
                &fastMappedFollowerMoEGroupedKernel<13u, kNativeQuantisedQ2_0Codebook, false, 15u>);

        return nullptr;
    }

    namespace mapped_follower_moe_grouped
    {
        /** @brief Explicit all-19-codebook compatibility grouped follower kernel (256 VGPRs/wave -> 0B spills). */
        __global__ __launch_bounds__(256, 1) void fastMappedFollowerMoEGroupedCompatKernel(
            MappedFollowerMoEGroupedArgs args,
            unsigned dynamic_bytes,
            NativeEmbeddingIQTables iq_tables)
        {
            __shared__ MappedFollowerGroupedStaticLds scratch;
            extern __shared__ __align__(16) unsigned char dynamic_storage[];
            fastMappedFollowerMoEGroupedBody<kFastDynamicCodebook, kFastDynamicCodebook, true, kFastDynamicCodebook>(
                args, dynamic_bytes, iq_tables, scratch, dynamic_storage);
        }
    } // namespace mapped_follower_moe_grouped

    const void *fastMappedFollowerMoEGroupedCompatFunction() noexcept
    {
        using namespace mapped_follower_moe;
        using namespace mapped_follower_moe_grouped;
        return reinterpret_cast<const void *>(&fastMappedFollowerMoEGroupedCompatKernel);
    }

    const void *fastMappedFollowerMoEPrefillShard1Function(
        std::uint32_t gate_mask, std::uint32_t down_mask) noexcept
    {
        using namespace mapped_follower_moe;
        using namespace mapped_follower_moe_prefill;
        std::uint8_t g = 0u, d = 0u;
        bool exp = false;
        if (decodeFollowerKey(gate_mask, down_mask, g, d, exp) && !exp)
        {
#define LLAMINAR_PFOLLOWER_IQ(G, D) \
    if (g == (G) && d == (D)) \
        return reinterpret_cast<const void *>(&fastMappedFollowerMoEPrefillKernel<(G), (D)>);

            // IQ4_NL (4) and IQ4_XS source-scale (24) homogeneous & mixed pairs.
            LLAMINAR_PFOLLOWER_IQ(4u, 4u)
            LLAMINAR_PFOLLOWER_IQ(4u, 7u)
            LLAMINAR_PFOLLOWER_IQ(4u, 8u)
            LLAMINAR_PFOLLOWER_IQ(4u, 19u)
            LLAMINAR_PFOLLOWER_IQ(24u, 24u)
            LLAMINAR_PFOLLOWER_IQ(24u, 4u)
            LLAMINAR_PFOLLOWER_IQ(24u, 6u)
            LLAMINAR_PFOLLOWER_IQ(24u, 7u)
            LLAMINAR_PFOLLOWER_IQ(24u, 8u)
            LLAMINAR_PFOLLOWER_IQ(24u, 19u)

            // All IQ1/IQ2/IQ3 codebooks (homogeneous + ALL 18 Unsloth QFN triples across all 13 quants!).
            LLAMINAR_PFOLLOWER_IQ(11u, 11u)
            LLAMINAR_PFOLLOWER_IQ(11u, 5u)
            LLAMINAR_PFOLLOWER_IQ(11u, 8u)
            LLAMINAR_PFOLLOWER_IQ(12u, 12u)
            LLAMINAR_PFOLLOWER_IQ(12u, 4u)
            LLAMINAR_PFOLLOWER_IQ(12u, 6u)
            LLAMINAR_PFOLLOWER_IQ(12u, kNativeQuantisedQ2_0Codebook)
            LLAMINAR_PFOLLOWER_IQ(13u, 13u)
            LLAMINAR_PFOLLOWER_IQ(13u, 4u)
            LLAMINAR_PFOLLOWER_IQ(13u, 5u)
            LLAMINAR_PFOLLOWER_IQ(13u, 6u)
            LLAMINAR_PFOLLOWER_IQ(13u, 8u)
            LLAMINAR_PFOLLOWER_IQ(13u, kNativeQuantisedQ2_0Codebook)
            LLAMINAR_PFOLLOWER_IQ(14u, 14u)
            LLAMINAR_PFOLLOWER_IQ(14u, kNativeQuantisedQ2_0Codebook)
            LLAMINAR_PFOLLOWER_IQ(15u, 15u)
            LLAMINAR_PFOLLOWER_IQ(15u, 4u)
            LLAMINAR_PFOLLOWER_IQ(15u, kNativeQuantisedQ2_0Codebook)
            LLAMINAR_PFOLLOWER_IQ(16u, 16u)

#undef LLAMINAR_PFOLLOWER_IQ
        }

        // UD-IQ1_S Layer 18 split Gate=IQ2_S (13) / Up=IQ2_XXS (15) with Down=Q2_0 (26).
        constexpr std::uint32_t kSplitIq2sIq2xxs = (std::uint32_t{1} << 13u) | (std::uint32_t{1} << 15u);
        constexpr std::uint32_t kQ2_0Mask = std::uint32_t{1} << kNativeQuantisedQ2_0Codebook;
        if (gate_mask == kSplitIq2sIq2xxs && down_mask == kQ2_0Mask)
            return reinterpret_cast<const void *>(
                &fastMappedFollowerMoEPrefillKernel<13u, kNativeQuantisedQ2_0Codebook, 15u>);

        return nullptr;
    }

    namespace mapped_follower_moe_prefill
    {
        /** @brief Explicit all-19-codebook compatibility prefill follower kernel (256 VGPRs/wave -> 0B spills). */
        __global__ __launch_bounds__(256, 1) void fastMappedFollowerMoEPrefillCompatKernel(
            MappedFollowerMoEPrefillArgs args,
            NativeEmbeddingIQTables iq_tables)
        {
            __shared__ PrefillSharedLds smem;
            fastMappedFollowerMoEPrefillBody<kFastDynamicCodebook, kFastDynamicCodebook, kFastDynamicCodebook>(
                args, iq_tables, smem);
        }
    } // namespace mapped_follower_moe_prefill

    const void *fastMappedFollowerMoEPrefillCompatFunction() noexcept
    {
        using namespace mapped_follower_moe_prefill;
        return reinterpret_cast<const void *>(&fastMappedFollowerMoEPrefillCompatKernel);
    }

} // namespace llaminar2::rocm
