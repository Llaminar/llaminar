/**
 * @file Test__ROCmRetainedPrefillCodebookDispatch.cpp
 * @brief Device-free unit tests proving complete specialized ROCm prefill shard coverage
 *        and explicit compatibility-layer isolation across all 19 NativeQuantised codebooks
 *        and all 13 quantized Qwen3.8-Flash-Next GGUF mixes (HCFFN, GDN, and QSA).
 */

#include <gtest/gtest.h>

#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillGDN.h"
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillHCFFN.h"
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillQSA.h"
#include "tensors/NativeQuantisedFormatInfo.h"

#include <array>
#include <cstdint>
#include <vector>

namespace llaminar2::rocm
{
namespace
{

constexpr std::uint64_t bit64(int cb) noexcept
{
    return std::uint64_t{1} << cb;
}

TEST(ROCmRetainedPrefillCodebookDispatch, CoversAll19HomogeneousCodebooksWithoutCompatFallback)
{
    using namespace retained_prefill_hc_ffn;
    constexpr std::array<int, 19> kAllCodebooks = {
        0, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19,
        static_cast<int>(kNativeQuantisedIQ4XSSourceScaleCodebook),
        static_cast<int>(kNativeQuantisedMXFP4Codebook),
        static_cast<int>(kNativeQuantisedQ2_0Codebook),
    };

    for (int cb : kAllCodebooks)
    {
        const auto shard = selectPrefillHCFFNCodebookShard(
            /*hc_down_cb=*/19, /*hc_up_cb=*/19,
            /*shared_gate_cb=*/19, /*shared_up_cb=*/19, /*shared_down_cb=*/19,
            /*routed_gate_up_mask=*/bit64(cb),
            /*routed_down_mask=*/bit64(cb));
        EXPECT_FALSE(isPrefillHCFFNCompatShard(shard))
            << "Homogeneous prefill HCFFN codebook " << cb << " unexpectedly fell into ShardGen";
    }
}

TEST(ROCmRetainedPrefillCodebookDispatch, CoversAll13QuantizedUnslothQFNMixesWithoutCompatFallback)
{
    using namespace retained_prefill_hc_ffn;
    constexpr int kIQ4NL = 4;
    constexpr int kQ4K = 5;
    constexpr int kQ5_0 = 6;
    constexpr int kQ5K = 7;
    constexpr int kQ6K = 8;
    constexpr int kIQ3XXS = 12;
    constexpr int kIQ2S = 13;
    constexpr int kIQ2XS = 14;
    constexpr int kIQ2XXS = 15;
    constexpr int kQ8_0 = 19;
    constexpr int kIQ4XS = static_cast<int>(kNativeQuantisedIQ4XSSourceScaleCodebook);
    constexpr int kQ2_0 = static_cast<int>(kNativeQuantisedQ2_0Codebook);

    struct HCFFNCase
    {
        const char *label;
        int hc_cb;
        int sh_gu_cb;
        int sh_dn_cb;
        std::uint64_t gu_mask;
        std::uint64_t dn_mask;
    };

    const std::vector<HCFFNCase> kUnslothHCFFNCases = {
        // 1. Q8_0
        {"Q8_0", kQ8_0, kQ8_0, kQ8_0, bit64(kQ8_0), bit64(kQ8_0)},
        // 2. UD-Q6_K_XL
        {"UD-Q6_K_XL_47L", kQ8_0, kQ8_0, kQ8_0, bit64(kQ6K), bit64(kQ8_0)},
        {"UD-Q6_K_XL_1L", kQ8_0, kQ8_0, kQ8_0, bit64(kQ8_0), bit64(kQ8_0)},
        // 3. UD-Q5_K_XL
        {"UD-Q5_K_XL_47L", kQ8_0, kQ8_0, kQ8_0, bit64(kQ5K), bit64(kQ8_0)},
        {"UD-Q5_K_XL_1L", kQ8_0, kQ8_0, kQ8_0, bit64(kQ6K), bit64(kQ8_0)},
        // 4. UD-Q4_K_XL
        {"UD-Q4_K_XL_43L", kQ8_0, kQ8_0, kQ8_0, bit64(kQ4K), bit64(kQ5K)},
        {"UD-Q4_K_XL_4L", kQ8_0, kQ8_0, kQ8_0, bit64(kQ4K), bit64(kQ8_0)},
        {"UD-Q4_K_XL_1L", kQ8_0, kQ8_0, kQ8_0, bit64(kQ5K), bit64(kQ8_0)},
        // 5. IQ4_NL (local, hc_ffn=IQ4_NL and hc_ffn=Q8_0)
        {"IQ4_NL_local_hc4", kIQ4NL, kQ8_0, kQ8_0, bit64(kIQ4NL), bit64(kIQ4NL)},
        {"IQ4_NL_local_hc19", kQ8_0, kQ8_0, kQ8_0, bit64(kIQ4NL), bit64(kIQ4NL)},
        // 6. UD-IQ4_XS (sh_gu in {Q6_K, Q8_0})
        {"UD-IQ4_XS_IQ3XXS_Q50_shQ6", kQ8_0, kQ6K, kQ8_0, bit64(kIQ3XXS), bit64(kQ5_0)},
        {"UD-IQ4_XS_IQ3XXS_Q50_shQ8", kQ8_0, kQ8_0, kQ8_0, bit64(kIQ3XXS), bit64(kQ5_0)},
        {"UD-IQ4_XS_IQ4XS_Q50_shQ6", kQ8_0, kQ6K, kQ8_0, bit64(kIQ4XS), bit64(kQ5_0)},
        {"UD-IQ4_XS_IQ4XS_Q50_shQ8", kQ8_0, kQ8_0, kQ8_0, bit64(kIQ4XS), bit64(kQ5_0)},
        {"UD-IQ4_XS_IQ3XXS_IQ4NL_shQ6", kQ8_0, kQ6K, kQ8_0, bit64(kIQ3XXS), bit64(kIQ4NL)},
        {"UD-IQ4_XS_IQ4XS_IQ4NL_shQ6", kQ8_0, kQ6K, kQ8_0, bit64(kIQ4XS), bit64(kIQ4NL)},
        {"UD-IQ4_XS_IQ2S_Q20_shQ6", kQ8_0, kQ6K, kQ8_0, bit64(kIQ2S), bit64(kQ2_0)},
        {"UD-IQ4_XS_IQ2S_IQ4NL_shQ6", kQ8_0, kQ6K, kQ8_0, bit64(kIQ2S), bit64(kIQ4NL)},
        // 7. UD-Q3_K_XL
        {"UD-Q3_K_XL_IQ2S_Q50_shQ6", kQ8_0, kQ6K, kQ8_0, bit64(kIQ2S), bit64(kQ5_0)},
        {"UD-Q3_K_XL_IQ2S_Q50_shQ8", kQ8_0, kQ8_0, kQ8_0, bit64(kIQ2S), bit64(kQ5_0)},
        // 8. UD-IQ3_XXS
        {"UD-IQ3_XXS_IQ2S_IQ4NL_shQ6", kQ8_0, kQ6K, kQ8_0, bit64(kIQ2S), bit64(kIQ4NL)},
        {"UD-IQ3_XXS_IQ3XXS_IQ4NL_shQ6", kQ8_0, kQ6K, kQ8_0, bit64(kIQ3XXS), bit64(kIQ4NL)},
        {"UD-IQ3_XXS_IQ2S_Q20_shQ6", kQ8_0, kQ6K, kQ8_0, bit64(kIQ2S), bit64(kQ2_0)},
        // 9. UD-Q2_K_XL
        {"UD-Q2_K_XL_IQ3XXS_Q20", kQ8_0, kQ8_0, kQ8_0, bit64(kIQ3XXS), bit64(kQ2_0)},
        {"UD-Q2_K_XL_IQ2XXS_Q20", kQ8_0, kQ8_0, kQ8_0, bit64(kIQ2XXS), bit64(kQ2_0)},
        {"UD-Q2_K_XL_IQ2XXS_IQ4NL", kQ8_0, kQ8_0, kQ8_0, bit64(kIQ2XXS), bit64(kIQ4NL)},
        // 10. UD-Q2_0
        {"UD-Q2_0_IQ2S_Q20", kQ8_0, kQ8_0, kQ8_0, bit64(kIQ2S), bit64(kQ2_0)},
        {"UD-Q2_0_IQ2XXS_Q20", kQ8_0, kQ8_0, kQ8_0, bit64(kIQ2XXS), bit64(kQ2_0)},
        {"UD-Q2_0_IQ2XXS_IQ4NL", kQ8_0, kQ8_0, kQ8_0, bit64(kIQ2XXS), bit64(kIQ4NL)},
        // 11. UD-IQ2_XS
        {"UD-IQ2_XS_IQ2S_Q50", kQ8_0, kQ8_0, kQ8_0, bit64(kIQ2S), bit64(kQ5_0)},
        // 12. UD-IQ1_M
        {"UD-IQ1_M_IQ2XS_Q20", kQ8_0, kQ8_0, kQ8_0, bit64(kIQ2XS), bit64(kQ2_0)},
        {"UD-IQ1_M_IQ2XXS_Q20", kQ8_0, kQ8_0, kQ8_0, bit64(kIQ2XXS), bit64(kQ2_0)},
        // 13. UD-IQ1_S (including mixed Gate=IQ2_S, Up=IQ2_XXS on layer 47!)
        {"UD-IQ1_S_IQ2XXS_Q20", kQ8_0, kQ8_0, kQ8_0, bit64(kIQ2XXS), bit64(kQ2_0)},
        {"UD-IQ1_S_IQ2S_Q20", kQ8_0, kQ8_0, kQ8_0, bit64(kIQ2S), bit64(kQ2_0)},
        {"UD-IQ1_S_mixed_IQ2S_IQ2XXS_Q20", kQ8_0, kQ8_0, kQ8_0, bit64(kIQ2S) | bit64(kIQ2XXS), bit64(kQ2_0)},
    };

    for (const auto &c : kUnslothHCFFNCases)
    {
        const auto shard = selectPrefillHCFFNCodebookShard(
            c.hc_cb, c.hc_cb, c.sh_gu_cb, c.sh_gu_cb, c.sh_dn_cb, c.gu_mask, c.dn_mask);
        EXPECT_FALSE(isPrefillHCFFNCompatShard(shard))
            << c.label << " resolved to " << prefillHCFFNCodebookShardName(shard);
    }
}

TEST(ROCmRetainedPrefillCodebookDispatch, CoversAllUnslothGDNAndQSAPrefillModesWithoutCompatFallback)
{
    using namespace retained_prefill_gdn;
    using namespace retained_prefill_qsa;

    // All quantized Unsloth QFN GDN (qkv, z, ssm_out) combinations + Q4_K bonus modes
    struct GdnCase
    {
        int qkv;
        int z;
        int out;
        PrefillGDNCodebookMode expected;
    };
    const std::array<GdnCase, 12> gdn_cases{{
        {19, 19, 19, PrefillGDNCodebookMode::Q8Only},   // Q8_0, UD-Q6_K_XL, UD-Q5_K_XL, UD-Q4_K_XL, IQ4_NL
        {8,  8,  19, PrefillGDNCodebookMode::Q6_Q8},    // UD-IQ4_XS, UD-Q3_K_XL
        {8,  8,  8,  PrefillGDNCodebookMode::Q6_Q6},    // UD-IQ3_XXS (35L)
        {19, 19, 8,  PrefillGDNCodebookMode::Q8_Q6},    // UD-IQ3_XXS (1L)
        {7,  7,  19, PrefillGDNCodebookMode::Q5_Q8},    // Q5_K+Q8_0
        {7,  7,  7,  PrefillGDNCodebookMode::Q5_Q5},    // Q5_K+Q5_K
        {8,  8,  7,  PrefillGDNCodebookMode::Q6_Q5},    // Q6_K+Q5_K
        {7,  8,  19, PrefillGDNCodebookMode::Q5Q6_Q8},  // UD-IQ1_M, UD-Q2_0 mixed qkv=Q5_K, z=Q6_K, out=Q8_0
        {7,  8,  7,  PrefillGDNCodebookMode::Q5Q6_Q5},  // UD-IQ1_S mixed qkv=Q5_K, z=Q6_K, out=Q5_K
        {19, 8,  19, PrefillGDNCodebookMode::Q8Q6_Q8},  // UD-IQ2_XS, UD-Q2_K_XL mixed qkv=Q8_0, z=Q6_K, out=Q8_0
        {5,  5,  19, PrefillGDNCodebookMode::Q4_Q8},    // Q4_K bonus
        {5,  5,  5,  PrefillGDNCodebookMode::Q4_Q4},    // Q4_K bonus
    }};
    for (const auto &c : gdn_cases)
    {
        const auto m = selectPrefillGDNCodebookMode(19, 19, c.qkv, c.z, c.out);
        EXPECT_EQ(m, c.expected) << "GDN qkv=" << c.qkv << " z=" << c.z << " out=" << c.out;
        EXPECT_FALSE(isPrefillGDNCompatCodebookMode(m)) << "GDN qkv=" << c.qkv << " z=" << c.z << " out=" << c.out;
    }

    // All quantized Unsloth QFN QSA Pre (Q8_0, Q6_K + Q5_K/Q4_K bonus) and Post Wo (Q8_0, Q6_K, Q5_K + Q4_K bonus)
    EXPECT_EQ(selectPrefillQSAPreCodebookMode(19, 19, 19, 19, 19), PrefillQSAPreCodebookMode::Q8Only);
    EXPECT_EQ(selectPrefillQSAPreCodebookMode(19, 19, 8, 8, 8), PrefillQSAPreCodebookMode::Q6Fast);
    EXPECT_EQ(selectPrefillQSAPreCodebookMode(19, 19, 7, 7, 7), PrefillQSAPreCodebookMode::Q5Fast);
    EXPECT_EQ(selectPrefillQSAPreCodebookMode(19, 19, 5, 5, 5), PrefillQSAPreCodebookMode::Q4Fast);
    EXPECT_FALSE(isPrefillQSAPreCompatCodebookMode(selectPrefillQSAPreCodebookMode(19, 19, 8, 8, 8)));
    EXPECT_FALSE(isPrefillQSAPreCompatCodebookMode(selectPrefillQSAPreCodebookMode(19, 19, 7, 7, 7)));

    EXPECT_EQ(selectPrefillQSAPostCodebookMode(19), PrefillQSAPostCodebookMode::Q8Only);
    EXPECT_EQ(selectPrefillQSAPostCodebookMode(8), PrefillQSAPostCodebookMode::Q6Fast);
    EXPECT_EQ(selectPrefillQSAPostCodebookMode(7), PrefillQSAPostCodebookMode::Q5Fast);
    EXPECT_EQ(selectPrefillQSAPostCodebookMode(5), PrefillQSAPostCodebookMode::Q4Fast);
    EXPECT_FALSE(isPrefillQSAPostCompatCodebookMode(selectPrefillQSAPostCodebookMode(7)));
    EXPECT_FALSE(isPrefillQSAPostCompatCodebookMode(selectPrefillQSAPostCodebookMode(5)));
}

TEST(ROCmRetainedPrefillCodebookDispatch, IsolatesUnseenCustomMixInExplicitCompatLayer)
{
    using namespace retained_prefill_hc_ffn;
    using namespace retained_prefill_gdn;
    using namespace retained_prefill_qsa;

    // HCFFN unseen custom combinations resolve cleanly to GeneralCompat (ShardGen)
    EXPECT_TRUE(isPrefillHCFFNCompatShard(
        selectPrefillHCFFNCodebookShard(19, 19, 19, 19, 19, bit64(17) | bit64(0), bit64(25))));
    EXPECT_TRUE(isPrefillHCFFNCompatShard(
        selectPrefillHCFFNCodebookShard(10, 10, 19, 19, 19, bit64(19), bit64(19))));
    EXPECT_TRUE(isPrefillHCFFNCompatShard(
        selectPrefillHCFFNCodebookShard(19, 19, 19, 19, 19, bit64(19), bit64(19), /*hc_injection_quantised=*/true)));
    EXPECT_TRUE(isPrefillHCFFNCompatShard(
        selectPrefillHCFFNCodebookShard(19, 19, 19, 19, 19, bit64(19), bit64(19), /*hc_injection_quantised=*/true, false, 19, /*hc_injection_cb=*/12)));
    // Flex Q4_K/Q5_K/Q6_K/Q8_0 HC/Shared + asymmetric routed pairs resolve cleanly without GeneralCompat
    EXPECT_EQ(
        selectPrefillHCFFNCodebookShard(19, 19, 19, 19, 19, bit64(19), bit64(19), /*hc_injection_quantised=*/true, false, 19, /*hc_injection_cb=*/8),
        PrefillHCFFNCodebookShard::ShardFlexQ58);
    EXPECT_EQ(
        selectPrefillHCFFNCodebookShard(19, 5, 5, 5, 5, bit64(16), bit64(15)),
        PrefillHCFFNCodebookShard::ShardFlexIQ12);
    EXPECT_EQ(
        selectPrefillHCFFNCodebookShard(19, 8, 8, 8, 8, bit64(11), bit64(24)),
        PrefillHCFFNCodebookShard::ShardFlexIQ23);
    EXPECT_EQ(
        selectPrefillHCFFNCodebookShard(19, 5, 7, 7, 7, bit64(24), bit64(5)),
        PrefillHCFFNCodebookShard::ShardFlexQ4);
    // Specialized inline Q8_0 (19) and IQ4_NL (4) HC injection dispatch without GeneralCompat
    EXPECT_EQ(
        selectPrefillHCFFNCodebookShard(19, 19, 19, 19, 19, bit64(19), bit64(19), /*hc_injection_quantised=*/true, false, 19, /*hc_injection_cb=*/19),
        PrefillHCFFNCodebookShard::ShardQ45b);
    EXPECT_EQ(
        selectPrefillHCFFNCodebookShard(4, 4, 19, 19, 19, bit64(4), bit64(4), /*hc_injection_quantised=*/true, false, 19, /*hc_injection_cb=*/4),
        PrefillHCFFNCodebookShard::ShardIQd);
    EXPECT_TRUE(isPrefillHCFFNCompatShard(
        selectPrefillHCFFNCodebookShard(19, 19, 19, 19, 19, bit64(19), bit64(19), false, /*router_quantised=*/true, /*router_cb=*/8)));

    // GDN mixed {Q4_K, Q5_K, Q6_K, Q8_0} resolves to MixQ4568; unseen combinations resolve to GeneralCompat
    EXPECT_EQ(selectPrefillGDNCodebookMode(19, 5, 5, 5, 8), PrefillGDNCodebookMode::MixQ4568);
    EXPECT_EQ(selectPrefillGDNCodebookMode(19, 19, 8, 7, 19), PrefillGDNCodebookMode::MixQ4568);
    EXPECT_TRUE(isPrefillGDNCompatCodebookMode(selectPrefillGDNCodebookMode(19, 19, 4, 4, 19)));
    EXPECT_TRUE(isPrefillGDNCompatCodebookMode(selectPrefillGDNCodebookMode(19, 19, 12, 12, 19)));
    EXPECT_TRUE(isPrefillGDNCompatCodebookMode(selectPrefillGDNCodebookMode(19, 19, 19, 19, 19, /*common_fast_ok=*/false)));

    // QSA mixed {Q4_K, Q5_K, Q6_K, Q8_0} resolves to MixQ4568; unseen combinations resolve to GeneralCompat
    EXPECT_EQ(selectPrefillQSAPreCodebookMode(19, 5, 7, 7, 7), PrefillQSAPreCodebookMode::MixQ4568);
    EXPECT_EQ(selectPrefillQSAPreCodebookMode(19, 19, 8, 19, 19), PrefillQSAPreCodebookMode::MixQ4568);
    EXPECT_TRUE(isPrefillQSAPreCompatCodebookMode(selectPrefillQSAPreCodebookMode(19, 19, 12, 12, 12)));
    EXPECT_TRUE(isPrefillQSAPreCompatCodebookMode(selectPrefillQSAPreCodebookMode(19, 19, 4, 19, 19)));
    EXPECT_TRUE(isPrefillQSAPreCompatCodebookMode(
        selectPrefillQSAPreCodebookMode(19, 19, 19, 19, 19, /*key_fast_ok=*/true, /*query_fast_ok=*/true, /*inj_fast_ok=*/false)));
    EXPECT_TRUE(isPrefillQSAPostCompatCodebookMode(selectPrefillQSAPostCodebookMode(4)));
    EXPECT_TRUE(isPrefillQSAPostCompatCodebookMode(selectPrefillQSAPostCodebookMode(12)));
}

} // namespace
} // namespace llaminar2::rocm
