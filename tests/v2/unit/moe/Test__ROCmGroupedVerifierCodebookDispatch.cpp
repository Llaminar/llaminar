/**
 * @file Test__ROCmGroupedVerifierCodebookDispatch.cpp
 * @brief Device-free unit tests proving complete specialized ROCm grouped-verifier
 *        (Compact8 + 1024) HCFFN & QSA coverage and M=1 ShExp=(Q6_K,Q6_K,Q8_0) symmetry
 *        across all 13 quantized Unsloth Qwen3.8-Flash-Next GGUF mixes (all 11 HF UD-*
 *        quants plus IQ4_NL and Q8_0), with strict ShardGen compat isolation for unseen mixes.
 */

#include <gtest/gtest.h>

#include "kernels/rocm/gemm/ROCmFastFullNativeHCFFN.h"
#include "kernels/rocm/gemm/ROCmMappedRetainedHCFFN.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFN.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierQSA.h"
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

constexpr std::uint32_t bit32(int cb) noexcept
{
    return std::uint32_t{1} << cb;
}

grouped_verifier_hc_ffn::GroupedVerifierHCFFNInvocation makeVerifierHCFFNInv(
    int row_capacity,
    int hc_cb,
    int sh_gu_cb,
    int sh_dn_cb,
    std::uint64_t gu_mask,
    std::uint64_t dn_mask) noexcept
{
    using namespace grouped_verifier_hc_ffn;
    static const float kDummySharedGateInp[4]{};

    GroupedVerifierHCFFNInvocation inv{};
    inv.row_capacity = row_capacity;
    inv.num_experts = 512;
    inv.top_k = 10;
    inv.routed_intermediate = 160;
    inv.shared_intermediate = 160;

    inv.hc.hidden = 2560;
    inv.hc.low_rank = 320;
    inv.hc.optional_read_logits_omittable = true;
    inv.hc.hc_down.encoding = WeightEncoding::NativeQuantised;
    inv.hc.hc_down.quantised.codebook_id = static_cast<std::uint8_t>(hc_cb);
    inv.hc.hc_down.k_partitions = 16;
    inv.hc.hc_up.encoding = WeightEncoding::NativeQuantised;
    inv.hc.hc_up.quantised.codebook_id = static_cast<std::uint8_t>(hc_cb);
    inv.hc.hc_up.k_partitions = 1;
    inv.hc.injection.encoding = WeightEncoding::Absent;

    inv.router_weights.encoding = WeightEncoding::FP16;
    inv.router_weights.n = 512;
    inv.router_weights.k = 2560;

    inv.shared_gate.encoding = WeightEncoding::NativeQuantised;
    inv.shared_gate.quantised.codebook_id = static_cast<std::uint8_t>(sh_gu_cb);
    inv.shared_gate.k_partitions = 16;
    inv.shared_up.encoding = WeightEncoding::NativeQuantised;
    inv.shared_up.quantised.codebook_id = static_cast<std::uint8_t>(sh_gu_cb);
    inv.shared_up.k_partitions = 16;
    inv.shared_down.encoding = WeightEncoding::NativeQuantised;
    inv.shared_down.quantised.codebook_id = static_cast<std::uint8_t>(sh_dn_cb);
    inv.shared_down.k_partitions = 5;
    inv.shared_gate_inp = kDummySharedGateInp;

    inv.routed_gate_k_partitions = 16;
    inv.routed_up_k_partitions = 16;
    inv.routed_down_k_partitions = 5;
    inv.routed_gate_up_codebook_mask = gu_mask;
    inv.routed_down_codebook_mask = dn_mask;
    return inv;
}

TEST(ROCmGroupedVerifierCodebookDispatch, CoversAll13UnslothQFNMixesInCompact8And1024WithoutCompat)
{
    using namespace grouped_verifier_hc_ffn;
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

    struct VerifierCase
    {
        const char *label;
        int hc_cb;
        int sh_gu_cb;
        int sh_dn_cb;
        std::uint64_t gu_mask;
        std::uint64_t dn_mask;
    };

    const std::vector<VerifierCase> kUnslothCases = {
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
        // 5. IQ4_NL (hc in {IQ4_NL, Q8_0})
        {"IQ4_NL_local_hc4", kIQ4NL, kQ8_0, kQ8_0, bit64(kIQ4NL), bit64(kIQ4NL)},
        {"IQ4_NL_local_hc19", kQ8_0, kQ8_0, kQ8_0, bit64(kIQ4NL), bit64(kIQ4NL)},
        // 6. UD-IQ4_XS
        {"UD-IQ4_XS_IQ3XXS_Q50_shQ6", kQ8_0, kQ6K, kQ8_0, bit64(kIQ3XXS), bit64(kQ5_0)},
        {"UD-IQ4_XS_IQ3XXS_Q50_shQ8", kQ8_0, kQ8_0, kQ8_0, bit64(kIQ3XXS), bit64(kQ5_0)},
        {"UD-IQ4_XS_IQ4XS_Q50_shQ6", kQ8_0, kQ6K, kQ8_0, bit64(kIQ4XS), bit64(kQ5_0)},
        {"UD-IQ4_XS_IQ4XS_Q50_shQ8", kQ8_0, kQ8_0, kQ8_0, bit64(kIQ4XS), bit64(kQ5_0)},
        {"UD-IQ4_XS_IQ3XXS_IQ4NL_shQ6", kQ8_0, kQ6K, kQ8_0, bit64(kIQ3XXS), bit64(kIQ4NL)},
        {"UD-IQ4_XS_IQ4XS_IQ4NL_shQ6", kQ8_0, kQ6K, kQ8_0, bit64(kIQ4XS), bit64(kIQ4NL)},
        {"UD-IQ4_XS_IQ2S_Q20_shQ6", kQ8_0, kQ6K, kQ8_0, bit64(kIQ2S), bit64(kQ2_0)},
        {"UD-IQ4_XS_IQ2S_IQ4NL_shQ6", kQ8_0, kQ6K, kQ8_0, bit64(kIQ2S), bit64(kIQ4NL)},
        // 7. UD-Q3_K_XL (explicitly includes ShExp Q6_K/Q8_0 + MoE IQ2_S/Q5_0!)
        {"UD-Q3_K_XL_IQ2S_Q50_shQ6", kQ8_0, kQ6K, kQ8_0, bit64(kIQ2S), bit64(kQ5_0)},
        {"UD-Q3_K_XL_IQ2S_Q50_shQ8", kQ8_0, kQ8_0, kQ8_0, bit64(kIQ2S), bit64(kQ5_0)},
        // 8. UD-IQ3_XXS
        {"UD-IQ3_XXS_IQ2S_IQ4NL_shQ6", kQ8_0, kQ6K, kQ8_0, bit64(kIQ2S), bit64(kIQ4NL)},
        {"UD-IQ3_XXS_IQ3XXS_IQ4NL_shQ6", kQ8_0, kQ6K, kQ8_0, bit64(kIQ3XXS), bit64(kIQ4NL)},
        {"UD-IQ3_XXS_IQ2S_Q20_shQ6", kQ8_0, kQ6K, kQ8_0, bit64(kIQ2S), bit64(kQ2_0)},
        {"UD-IQ3_XXS_IQ4XS_IQ4NL_shQ6", kQ8_0, kQ6K, kQ8_0, bit64(kIQ4XS), bit64(kIQ4NL)},
        // 9. UD-Q2_K_XL + defensive ShExp Q6_K/Q8_0 symmetry
        {"UD-Q2_K_XL_IQ3XXS_Q20_shQ8", kQ8_0, kQ8_0, kQ8_0, bit64(kIQ3XXS), bit64(kQ2_0)},
        {"UD-Q2_K_XL_IQ3XXS_Q20_shQ6", kQ8_0, kQ6K, kQ8_0, bit64(kIQ3XXS), bit64(kQ2_0)},
        {"UD-Q2_K_XL_IQ2XXS_Q20_shQ8", kQ8_0, kQ8_0, kQ8_0, bit64(kIQ2XXS), bit64(kQ2_0)},
        {"UD-Q2_K_XL_IQ2XXS_Q20_shQ6", kQ8_0, kQ6K, kQ8_0, bit64(kIQ2XXS), bit64(kQ2_0)},
        {"UD-Q2_K_XL_IQ2XXS_IQ4NL_shQ8", kQ8_0, kQ8_0, kQ8_0, bit64(kIQ2XXS), bit64(kIQ4NL)},
        {"UD-Q2_K_XL_IQ2XXS_IQ4NL_shQ6", kQ8_0, kQ6K, kQ8_0, bit64(kIQ2XXS), bit64(kIQ4NL)},
        // 10. UD-Q2_0
        {"UD-Q2_0_IQ2S_Q20", kQ8_0, kQ8_0, kQ8_0, bit64(kIQ2S), bit64(kQ2_0)},
        {"UD-Q2_0_IQ2S_IQ4NL", kQ8_0, kQ8_0, kQ8_0, bit64(kIQ2S), bit64(kIQ4NL)},
        // 11. UD-IQ2_XS
        {"UD-IQ2_XS_IQ2S_Q50", kQ8_0, kQ8_0, kQ8_0, bit64(kIQ2S), bit64(kQ5_0)},
        // 12. UD-IQ1_M
        {"UD-IQ1_M_IQ2XS_Q20", kQ8_0, kQ8_0, kQ8_0, bit64(kIQ2XS), bit64(kQ2_0)},
        // 13. UD-IQ1_S (mixed Gate=IQ2_S, Up=IQ2_XXS)
        {"UD-IQ1_S_mixed_IQ2S_IQ2XXS_Q20", kQ8_0, kQ8_0, kQ8_0, bit64(kIQ2S) | bit64(kIQ2XXS), bit64(kQ2_0)},
    };

    for (const auto &c : kUnslothCases)
    {
        bool iq8 = false, compat8 = true;
        const auto inv8 = makeVerifierHCFFNInv(8, c.hc_cb, c.sh_gu_cb, c.sh_dn_cb, c.gu_mask, c.dn_mask);
        const void *fn8 = resolveROCmGroupedVerifierHCFFNKernel(inv8, /*arch_major=*/9, /*warp_size=*/64, /*cu_count=*/60, iq8, compat8);
        EXPECT_NE(fn8, nullptr) << "Compact8 " << c.label;
        EXPECT_FALSE(compat8) << "Compact8 fell into ShardGen for " << c.label;

        bool iq16 = false, compat16 = true;
        const auto inv16 = makeVerifierHCFFNInv(16, c.hc_cb, c.sh_gu_cb, c.sh_dn_cb, c.gu_mask, c.dn_mask);
        const void *fn16 = resolveROCmGroupedVerifierHCFFNKernel(inv16, /*arch_major=*/9, /*warp_size=*/64, /*cu_count=*/60, iq16, compat16);
        EXPECT_NE(fn16, nullptr) << "HCFFN16 " << c.label;
        EXPECT_FALSE(compat16) << "HCFFN16 fell into ShardGen for " << c.label;
        EXPECT_NE(fn8, fn16) << "Compact8 and HCFFN16 must select distinct compiled kernels for " << c.label;
    }

    // Verify M=1 Decode ShardIQc ShExp=(Q6_K,Q6_K,Q8_0) symmetry matches Prefill & Verifier.
    const std::array<std::pair<int, int>, 3> kM1ShQ6Symmetry{{
        {kIQ3XXS, kQ2_0},
        {kIQ2XXS, kQ2_0},
        {kIQ2XXS, kIQ4NL},
    }};
    for (const auto &[rg, rd] : kM1ShQ6Symmetry)
    {
        ResidentMoEFFNExecutionMasks exec{};
        exec.routed_gate = bit32(rg);
        exec.routed_down = bit32(rd);
        exec.shared_gate = bit32(kQ6K);
        exec.shared_down = bit32(kQ8_0);
        const void *spec = fastFullNativeHCFFNSpecializedFunction(exec);
        const void *compact = fastFullNativeHCFFNSpecializedCompactFunction(exec);
        const void *mapped = fastMappedFFNSuffixSpecializedFunction(exec);
        EXPECT_NE(spec, nullptr) << "M1 Full rg=" << rg << " rd=" << rd;
        EXPECT_NE(compact, nullptr) << "M1 Compact rg=" << rg << " rd=" << rd;
        EXPECT_NE(mapped, nullptr) << "M1 Mapped rg=" << rg << " rd=" << rd;
        EXPECT_FALSE(isFastFullNativeHCFFNCompatFunction(spec));
        EXPECT_FALSE(isFastFullNativeHCFFNCompatFunction(compact));
        EXPECT_FALSE(isFastMappedFFNSuffixCompatFunction(mapped));
    }
}

TEST(ROCmGroupedVerifierCodebookDispatch, CoversAllUnslothQSAQuantMixesAndIsolatesUnseenCompat)
{
    using namespace grouped_verifier_qsa;
    using namespace grouped_verifier_hc_ffn;

    for (const std::uint8_t cb : std::array<std::uint8_t, 4>{19u, 8u, 7u, 5u})
    {
        GroupedVerifierQSAPreInvocation pre{};
        pre.hc.hidden = 2560;
        pre.hc.hc_down.quantised.codebook_id = 19u;
        pre.hc.hc_up.quantised.codebook_id = 19u;
        pre.hc.injection.encoding = WeightEncoding::Absent;
        pre.has_qsa_indexer = true;
        pre.qsa_key.encoding = WeightEncoding::BF16;
        pre.has_query_proj = true;
        pre.qsa_query.encoding = WeightEncoding::BF16;
        pre.wq.quantised.codebook_id = cb;
        pre.wk.quantised.codebook_id = cb;
        pre.wv.quantised.codebook_id = cb;

        bool iq = false, compat = true;
        const void *fn_pre = resolveROCmGroupedVerifierQSAPreKernel(pre, iq, compat);
        EXPECT_NE(fn_pre, nullptr) << "QSA Pre cb=" << int(cb);
        EXPECT_FALSE(compat) << "QSA Pre cb=" << int(cb);

        GroupedVerifierQSAPostInvocation post{};
        post.feature_dim = 1536;
        post.wo.quantised.codebook_id = cb;
        bool iq_post = false, compat_post = true;
        const void *fn_post = resolveROCmGroupedVerifierQSAPostKernel(post, iq_post, compat_post);
        EXPECT_NE(fn_post, nullptr) << "QSA Post cb=" << int(cb);
        EXPECT_FALSE(compat_post) << "QSA Post cb=" << int(cb);
    }

    // Unseen custom mixes isolate explicitly into ShardGen (uses_compat == true).
    {
        bool iq = false, compat = false;
        const auto unseen_hcffn = makeVerifierHCFFNInv(8, 19, 19, 19, bit64(17) | bit64(0), bit64(25));
        const void *fn = resolveROCmGroupedVerifierHCFFNKernel(unseen_hcffn, 9, 64, 60, iq, compat);
        EXPECT_NE(fn, nullptr);
        EXPECT_TRUE(compat);
        EXPECT_TRUE(iq);
    }
    {
        GroupedVerifierQSAPreInvocation unseen_pre{};
        unseen_pre.hc.hidden = 2560;
        unseen_pre.hc.hc_down.quantised.codebook_id = 19u;
        unseen_pre.hc.hc_up.quantised.codebook_id = 19u;
        unseen_pre.wq.quantised.codebook_id = 12u;
        unseen_pre.wk.quantised.codebook_id = 12u;
        unseen_pre.wv.quantised.codebook_id = 12u;
        bool iq = false, compat = false;
        const void *fn = resolveROCmGroupedVerifierQSAPreKernel(unseen_pre, iq, compat);
        EXPECT_NE(fn, nullptr);
        EXPECT_TRUE(compat);
    }
    {
        GroupedVerifierQSAPostInvocation unseen_post{};
        unseen_post.feature_dim = 1536;
        unseen_post.wo.quantised.codebook_id = 12u;
        bool iq = false, compat = false;
        const void *fn = resolveROCmGroupedVerifierQSAPostKernel(unseen_post, iq, compat);
        EXPECT_NE(fn, nullptr);
        EXPECT_TRUE(compat);
    }
}

TEST(ROCmGroupedVerifierCodebookDispatch, PredictorQ40DispatchesM1Q4Compact8And1024WithoutCompat)
{
    using namespace grouped_verifier_hc_ffn;
    constexpr int kQ4_0 = 0;
    constexpr int kQ8_0 = 19;

    // 1. M=1 on gfx906 (60 CU) selects specialized M1Q4 across TP=4/2/1 widths
    //    (Fr/Fs in {160, 320, 640}), distinct from M1Q8, Compact8, and 1024!
    bool iq_m1_q8 = false, compat_m1_q8 = true;
    const auto inv_m1_q8 = makeVerifierHCFFNInv(1, kQ8_0, kQ8_0, kQ8_0, bit64(kQ8_0), bit64(kQ8_0));
    const void *fn_m1_q8 = resolveROCmGroupedVerifierHCFFNKernel(inv_m1_q8, 9, 64, 60, iq_m1_q8, compat_m1_q8);
    ASSERT_NE(fn_m1_q8, nullptr);
    EXPECT_FALSE(compat_m1_q8);
    EXPECT_FALSE(iq_m1_q8);

    const void *fn_m1_q4_ref = nullptr;
    for (const int width : std::array<int, 3>{160, 320, 640})
    {
        auto inv = makeVerifierHCFFNInv(1, kQ8_0, kQ8_0, kQ8_0, bit64(kQ4_0), bit64(kQ4_0));
        inv.routed_intermediate = width;
        inv.shared_intermediate = width;
        const int down_kp = (width == 640) ? 10 : (width / 32);
        inv.routed_down_k_partitions = down_kp;
        inv.shared_down.k_partitions = down_kp;
        bool iq = false, compat = true;
        const void *fn = resolveROCmGroupedVerifierHCFFNKernel(inv, 9, 64, 60, iq, compat);
        ASSERT_NE(fn, nullptr) << "M1Q4 width=" << width;
        EXPECT_FALSE(compat) << "M1Q4 fell into ShardGen for width=" << width;
        EXPECT_FALSE(iq) << "M1Q4 should not require IQ tables for width=" << width;
        EXPECT_NE(fn, fn_m1_q8) << "M1Q4 must be distinct from M1Q8";
        if (fn_m1_q4_ref == nullptr)
            fn_m1_q4_ref = fn;
        else
            EXPECT_EQ(fn, fn_m1_q4_ref);
    }

    // 2. M=8 (Compact8) and M=16 (1024) on gfx906 select specialized ShardQ40 kernels (no compat!).
    bool iq8 = false, compat8 = true;
    const auto inv8 = makeVerifierHCFFNInv(8, kQ8_0, kQ8_0, kQ8_0, bit64(kQ4_0), bit64(kQ4_0));
    const void *fn8 = resolveROCmGroupedVerifierHCFFNKernel(inv8, 9, 64, 60, iq8, compat8);
    ASSERT_NE(fn8, nullptr);
    EXPECT_FALSE(compat8);
    EXPECT_FALSE(iq8);
    EXPECT_NE(fn8, fn_m1_q4_ref);

    bool iq16 = false, compat16 = true;
    const auto inv16 = makeVerifierHCFFNInv(16, kQ8_0, kQ8_0, kQ8_0, bit64(kQ4_0), bit64(kQ4_0));
    const void *fn16 = resolveROCmGroupedVerifierHCFFNKernel(inv16, 9, 64, 60, iq16, compat16);
    ASSERT_NE(fn16, nullptr);
    EXPECT_FALSE(compat16);
    EXPECT_FALSE(iq16);
    EXPECT_NE(fn16, fn8);
    EXPECT_NE(fn16, fn_m1_q4_ref);

    // 3. RDNA3 / gfx1100 (wave32, 48 CU) and arbitrary gfx9 CU counts select specialized ShardQ40 1024 without compat!
    for (const int cap : std::array<int, 3>{1, 8, 16})
    {
        bool iq = false, compat = true;
        const auto inv = makeVerifierHCFFNInv(cap, kQ8_0, kQ8_0, kQ8_0, bit64(kQ4_0), bit64(kQ4_0));
        const void *fn_rdna3 = resolveROCmGroupedVerifierHCFFNKernel(inv, 11, 32, 48, iq, compat);
        ASSERT_NE(fn_rdna3, nullptr) << "gfx1100 cap=" << cap;
        EXPECT_FALSE(compat) << "gfx1100 fell into ShardGen for cap=" << cap;
        EXPECT_FALSE(iq);
        EXPECT_EQ(fn_rdna3, fn16);

        bool iq_cu = false, compat_cu = true;
        const void *fn_cu64 = resolveROCmGroupedVerifierHCFFNKernel(inv, 9, 64, 64, iq_cu, compat_cu);
        ASSERT_NE(fn_cu64, nullptr) << "gfx9 cu=64 cap=" << cap;
        EXPECT_FALSE(compat_cu);
        EXPECT_FALSE(iq_cu);
        EXPECT_EQ(fn_cu64, fn16);
    }
}

} // namespace
} // namespace llaminar2::rocm
