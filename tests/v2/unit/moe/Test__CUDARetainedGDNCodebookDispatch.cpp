/**
 * @file Test__CUDARetainedGDNCodebookDispatch.cpp
 * @brief Device-free unit tests proving complete specialized CUDA codebook coverage
 *        across all 11 HuggingFace `UD-*` Qwen3.8-Flash-Next quant mixes (plus Q8_0
 *        and IQ4_NL) for GDN (Prefill, Grouped Verifier M=1..16, Retained M=1), QSA,
 *        and HCFFN, plus explicit compatibility-layer isolation for unseen mixes.
 */

#include <gtest/gtest.h>

#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierGDN.h"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierQSA.h"
#include "kernels/cuda/qwen4exp/CUDARetainedGDN.h"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillGDN.h"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillHCFFN.h"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillQSA.h"
#include "tensors/NativeQuantisedFormatInfo.h"

#include <array>
#include <cstdint>
#include <vector>

namespace llaminar2::cuda
{
namespace
{

constexpr std::uint64_t bit64(int cb) noexcept
{
    return std::uint64_t{1} << cb;
}

TEST(CUDARetainedGDNCodebookDispatch, CoversAll11HFUDGDNMixesAcrossAllThreeMegakernels)
{
    using namespace retained_prefill_gdn;
    using namespace grouped_verifier_gdn;
    using namespace qwen4exp;

    struct GdnCase
    {
        const char *label;
        std::uint8_t qkv;
        std::uint8_t z;
        std::uint8_t out;
        PrefillGDNCodebookMode expected_prefill;
        VerifierGDNCodebookMode expected_verifier;
        RetainedGDNCodebookMode expected_m1;
    };

    const std::array<GdnCase, 10> cases{{
        {"Q8Only_UD_Q4_Q5_Q6_XL", 19u, 19u, 19u,
         PrefillGDNCodebookMode::Q8Only, VerifierGDNCodebookMode::Q8Only, RetainedGDNCodebookMode::Q8Only},
        {"Q6_Q8_UD_Q3_XL_IQ4_XS", 8u, 8u, 19u,
         PrefillGDNCodebookMode::Q6_Q8, VerifierGDNCodebookMode::Q6_Q8, RetainedGDNCodebookMode::Q6_Q8},
        {"Q6_Q6_UD_IQ3_XXS_35L", 8u, 8u, 8u,
         PrefillGDNCodebookMode::Q6_Q6, VerifierGDNCodebookMode::Q6_Q6, RetainedGDNCodebookMode::Q6_Q6},
        {"Q8_Q6_UD_IQ3_XXS_1L", 19u, 19u, 8u,
         PrefillGDNCodebookMode::Q8_Q6, VerifierGDNCodebookMode::Q8_Q6, RetainedGDNCodebookMode::Q8_Q6},
        {"Q8_Q6_Q8_UD_IQ2_XS_Q2_K_XL_36L", 19u, 8u, 19u,
         PrefillGDNCodebookMode::Q8_Q6_Q8, VerifierGDNCodebookMode::Q8_Q6_Q8, RetainedGDNCodebookMode::Q8_Q6_Q8},
        {"Q5_Q6_Q8_UD_IQ1_M_Q2_0_36L", 7u, 8u, 19u,
         PrefillGDNCodebookMode::Q5_Q6_Q8, VerifierGDNCodebookMode::Q5_Q6_Q8, RetainedGDNCodebookMode::Q5_Q6_Q8},
        {"Q5_Q6_Q5_UD_IQ1_S_36L", 7u, 8u, 7u,
         PrefillGDNCodebookMode::Q5_Q6_Q5, VerifierGDNCodebookMode::Q5_Q6_Q5, RetainedGDNCodebookMode::Q5_Q6_Q5},
        {"Q5_Q6_Q6_mixed", 7u, 8u, 8u,
         PrefillGDNCodebookMode::Q5_Q6_Q6, VerifierGDNCodebookMode::Q5_Q6_Q6, RetainedGDNCodebookMode::Q5_Q6_Q6},
        {"Q5_Q8_uniform", 7u, 7u, 19u,
         PrefillGDNCodebookMode::Q5_Q8, VerifierGDNCodebookMode::Q5_Q8, RetainedGDNCodebookMode::Q5_Q8},
        {"Q5_Q5_uniform", 7u, 7u, 7u,
         PrefillGDNCodebookMode::Q5_Q5, VerifierGDNCodebookMode::Q5_Q5, RetainedGDNCodebookMode::Q5_Q5},
    }};

    for (const auto &c : cases)
    {
        const auto pf = selectPrefillGDNCodebookMode(19u, 19u, c.qkv, c.z, c.out);
        const auto gv = selectVerifierGDNCodebookMode(19u, 19u, c.qkv, c.z, c.out);
        const auto m1 = selectRetainedGDNCodebookMode(19u, 19u, c.qkv, c.z, c.out);
        EXPECT_EQ(pf, c.expected_prefill) << c.label;
        EXPECT_EQ(gv, c.expected_verifier) << c.label;
        EXPECT_EQ(m1, c.expected_m1) << c.label;
        EXPECT_FALSE(isPrefillGDNCompatCodebookMode(pf)) << c.label;
        EXPECT_FALSE(isVerifierGDNCompatCodebookMode(gv)) << c.label;
        EXPECT_FALSE(isRetainedGDNCompatCodebookMode(m1)) << c.label;
    }

    // Bonus Q4_K prefill modes remain specialized
    EXPECT_EQ(selectPrefillGDNCodebookMode(19u, 19u, 5u, 5u, 19u), PrefillGDNCodebookMode::Q4_Q8);
    EXPECT_EQ(selectPrefillGDNCodebookMode(19u, 19u, 5u, 5u, 5u), PrefillGDNCodebookMode::Q4_Q4);
    EXPECT_EQ(selectPrefillGDNCodebookMode(19u, 19u, 8u, 8u, 7u), PrefillGDNCodebookMode::Q6_Q5);
}

TEST(CUDARetainedGDNCodebookDispatch, CoversAll11HFUDQSAAndHCFFNMixesWithoutCompat)
{
    using namespace retained_prefill_qsa;
    using namespace grouped_verifier_qsa;
    using namespace retained_prefill_hc_ffn;

    for (std::uint8_t cb : {std::uint8_t{19u}, std::uint8_t{8u}, std::uint8_t{7u}, std::uint8_t{5u}})
    {
        EXPECT_FALSE(isPrefillQSAPreCompatCodebookMode(selectPrefillQSAPreCodebookMode(19u, 19u, cb, cb, cb)));
        EXPECT_FALSE(isPrefillQSAPostCompatCodebookMode(selectPrefillQSAPostCodebookMode(cb)));
        EXPECT_FALSE(isVerifierQSACompatCodebookMode(selectVerifierQSAPreCodebookMode(19u, 19u, cb, cb, cb)));
        EXPECT_FALSE(isVerifierQSACompatCodebookMode(selectVerifierQSAPostCodebookMode(cb)));
    }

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
        int sh_gu_cb;
        int sh_dn_cb;
        std::uint64_t gu_mask;
        std::uint64_t dn_mask;
    };

    const std::vector<HCFFNCase> cases = {
        {"UD-Q6_K_XL_47L", kQ8_0, kQ8_0, bit64(kQ6K), bit64(kQ8_0)},
        {"UD-Q6_K_XL_1L", kQ8_0, kQ8_0, bit64(kQ8_0), bit64(kQ8_0)},
        {"UD-Q5_K_XL_47L", kQ8_0, kQ8_0, bit64(kQ5K), bit64(kQ8_0)},
        {"UD-Q4_K_XL_43L", kQ8_0, kQ8_0, bit64(kQ4K), bit64(kQ5K)},
        {"UD-Q4_K_XL_4L", kQ8_0, kQ8_0, bit64(kQ4K), bit64(kQ8_0)},
        {"UD-IQ4_XS_IQ3XXS_Q50_shQ6", kQ6K, kQ8_0, bit64(kIQ3XXS), bit64(kQ5_0)},
        {"UD-IQ4_XS_IQ4XS_Q50_shQ6", kQ6K, kQ8_0, bit64(kIQ4XS), bit64(kQ5_0)},
        {"UD-Q3_K_XL_IQ2S_Q50_shQ6", kQ6K, kQ8_0, bit64(kIQ2S), bit64(kQ5_0)},
        {"UD-IQ3_XXS_IQ2S_IQ4NL_shQ6", kQ6K, kQ8_0, bit64(kIQ2S), bit64(kIQ4NL)},
        {"UD-IQ3_XXS_IQ3XXS_IQ4NL_shQ6", kQ6K, kQ8_0, bit64(kIQ3XXS), bit64(kIQ4NL)},
        {"UD-Q2_K_XL_IQ3XXS_Q20_shQ6", kQ6K, kQ8_0, bit64(kIQ3XXS), bit64(kQ2_0)},
        {"UD-Q2_K_XL_IQ2S_Q20_shQ6", kQ6K, kQ8_0, bit64(kIQ2S), bit64(kQ2_0)},
        {"UD-Q2_K_XL_IQ2XXS_Q20_shQ6", kQ6K, kQ8_0, bit64(kIQ2XXS), bit64(kQ2_0)},
        {"UD-IQ2_XS_IQ2S_Q20_shQ8", kQ8_0, kQ8_0, bit64(kIQ2S), bit64(kQ2_0)},
        {"UD-IQ2_XS_IQ2XXS_Q20_shQ8", kQ8_0, kQ8_0, bit64(kIQ2XXS), bit64(kQ2_0)},
        {"UD-IQ2_XS_IQ2S_Q50_shQ8", kQ8_0, kQ8_0, bit64(kIQ2S), bit64(kQ5_0)},
        {"UD-Q2_0_IQ2S_Q20_shQ8", kQ8_0, kQ8_0, bit64(kIQ2S), bit64(kQ2_0)},
        {"UD-Q2_0_IQ2XXS_Q20_shQ8", kQ8_0, kQ8_0, bit64(kIQ2XXS), bit64(kQ2_0)},
        {"UD-IQ1_M_IQ2XS_Q20", kQ8_0, kQ8_0, bit64(kIQ2XS), bit64(kQ2_0)},
        {"UD-IQ1_S_mixed_IQ2S_IQ2XXS_Q20", kQ8_0, kQ8_0, bit64(kIQ2S) | bit64(kIQ2XXS), bit64(kQ2_0)},
    };

    for (const auto &c : cases)
    {
        const auto shard = selectPrefillHCFFNCodebookShard(
            kQ8_0, kQ8_0, c.sh_gu_cb, c.sh_gu_cb, c.sh_dn_cb, c.gu_mask, c.dn_mask);
        EXPECT_NE(shard, PrefillHCFFNCodebookShard::GeneralCompat) << c.label;
    }
}

TEST(CUDARetainedGDNCodebookDispatch, IsolatesUnseenGDNMixesInExplicitCompatLayer)
{
    using namespace retained_prefill_gdn;
    using namespace grouped_verifier_gdn;
    using namespace qwen4exp;

    // Non-Q8 HC prefix, unseen QKV/Z mixes, or common_fast_ok=false isolate cleanly to compat
    EXPECT_TRUE(isPrefillGDNCompatCodebookMode(selectPrefillGDNCodebookMode(8u, 19u, 19u, 8u, 19u)));
    EXPECT_TRUE(isVerifierGDNCompatCodebookMode(selectVerifierGDNCodebookMode(8u, 19u, 19u, 8u, 19u)));
    EXPECT_TRUE(isRetainedGDNCompatCodebookMode(selectRetainedGDNCodebookMode(8u, 19u, 19u, 8u, 19u)));

    EXPECT_TRUE(isPrefillGDNCompatCodebookMode(selectPrefillGDNCodebookMode(19u, 19u, 19u, 8u, 8u)));
    EXPECT_TRUE(isVerifierGDNCompatCodebookMode(selectVerifierGDNCodebookMode(19u, 19u, 19u, 8u, 8u)));
    EXPECT_TRUE(isRetainedGDNCompatCodebookMode(selectRetainedGDNCodebookMode(19u, 19u, 19u, 8u, 8u)));

    EXPECT_TRUE(isPrefillGDNCompatCodebookMode(selectPrefillGDNCodebookMode(19u, 19u, 8u, 7u, 19u)));
    EXPECT_TRUE(isVerifierGDNCompatCodebookMode(selectVerifierGDNCodebookMode(19u, 19u, 8u, 7u, 19u)));
    EXPECT_TRUE(isRetainedGDNCompatCodebookMode(selectRetainedGDNCodebookMode(19u, 19u, 8u, 7u, 19u)));

    EXPECT_TRUE(isPrefillGDNCompatCodebookMode(selectPrefillGDNCodebookMode(19u, 19u, 19u, 8u, 19u, false)));
    EXPECT_TRUE(isVerifierGDNCompatCodebookMode(selectVerifierGDNCodebookMode(19u, 19u, 19u, 8u, 19u, false)));
    EXPECT_TRUE(isRetainedGDNCompatCodebookMode(selectRetainedGDNCodebookMode(19u, 19u, 19u, 8u, 19u, false)));
}

} // namespace
} // namespace llaminar2::cuda
