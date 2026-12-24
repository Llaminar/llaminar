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

TEST(ROCmGroupedVerifierCodebookDispatch, CoversQwen435BA3BQuantsM1TP4InlinePeerPushAndPredictorWithoutCompat)
{
    using namespace grouped_verifier_hc_ffn;
    constexpr int kQ4K = 5;
    constexpr int kQ5K = 7;
    constexpr int kQ6K = 8;
    constexpr int kQ8_0 = 19;

    auto makeQwen4Inv = [](int row_capacity, int hc_cb, int sh_gu_cb, int sh_dn_cb,
                           std::uint64_t gu_mask, std::uint64_t dn_mask,
                           int width, WeightEncoding router_enc) noexcept {
        auto inv = makeVerifierHCFFNInv(row_capacity, hc_cb, sh_gu_cb, sh_dn_cb, gu_mask, dn_mask);
        inv.hc.hidden = 2048;
        inv.hc.low_rank = 256;
        inv.num_experts = 256;
        inv.top_k = 8;
        inv.routed_intermediate = width;
        inv.shared_intermediate = width;
        inv.router_weights.encoding = router_enc;
        inv.router_weights.n = 256;
        inv.router_weights.k = 2048;
        const int dn_kp = (width == 128) ? 4 : 16;
        inv.routed_down_k_partitions = dn_kp;
        inv.shared_down.k_partitions = dn_kp;
        return inv;
    };

    // 1. 4xMI50 TP=4 M=1 trunk & predictor mixes dispatch to dedicated inline-PeerPush Qwen4 M1 megakernels.
    struct M1Case
    {
        const char *label;
        int r_gu;
        int r_dn;
        WeightEncoding router_enc;
    };
    const std::array<M1Case, 7> kM1Cases{{
        {"UD-Q4_K_XL_trunk", kQ4K, kQ6K, WeightEncoding::FP16},
        {"UD-Q5_K_M_trunk", kQ5K, kQ6K, WeightEncoding::FP16},
        {"UD-Q6_K_XL_trunk", kQ6K, kQ6K, WeightEncoding::FP16},
        {"Q8_0_fp16_router", kQ8_0, kQ8_0, WeightEncoding::FP16},
        {"Q8_0_fp32_router", kQ8_0, kQ8_0, WeightEncoding::FP32},
        {"Q4K_Q5K_mix", kQ4K, kQ5K, WeightEncoding::FP16},
        {"Q5K_Q5K_mix", kQ5K, kQ5K, WeightEncoding::FP16},
    }};
    for (const auto &c : kM1Cases)
    {
        bool iq = false, compat = true;
        const auto inv = makeQwen4Inv(1, kQ8_0, kQ8_0, kQ8_0, bit64(c.r_gu), bit64(c.r_dn), 128, c.router_enc);
        const void *fn = resolveROCmGroupedVerifierHCFFNKernel(inv, 9, 64, 60, iq, compat);
        ASSERT_NE(fn, nullptr) << c.label;
        EXPECT_FALSE(compat) << c.label;
        EXPECT_FALSE(iq) << c.label;
        EXPECT_TRUE(isROCmHCFFNM1TP4InlinePeerPushKernel(fn)) << c.label;
    }

    // 2. 1xMI50 (Fr=Fs=512) M=1 trunk mixes dispatch to dedicated single-GPU Qwen4 M1 megakernel
    //    (non-compat, non-PeerPush, distinct from TP=4 M=1 and Compact8/1024).
    const void *fn_single_ref = nullptr;
    for (const auto &c : kM1Cases)
    {
        bool iq = false, compat = true;
        const auto inv_single = makeQwen4Inv(1, kQ8_0, kQ8_0, kQ8_0, bit64(c.r_gu), bit64(c.r_dn), 512, c.router_enc);
        const void *fn_single = resolveROCmGroupedVerifierHCFFNKernel(inv_single, 9, 64, 60, iq, compat);
        ASSERT_NE(fn_single, nullptr) << "1xMI50 " << c.label;
        EXPECT_FALSE(compat) << "1xMI50 " << c.label;
        EXPECT_FALSE(iq) << "1xMI50 " << c.label;
        EXPECT_FALSE(isROCmHCFFNM1TP4InlinePeerPushKernel(fn_single)) << "1xMI50 " << c.label;

        bool iq_tp4 = false, compat_tp4 = true;
        const auto inv_tp4 = makeQwen4Inv(1, kQ8_0, kQ8_0, kQ8_0, bit64(c.r_gu), bit64(c.r_dn), 128, c.router_enc);
        const void *fn_tp4 = resolveROCmGroupedVerifierHCFFNKernel(inv_tp4, 9, 64, 60, iq_tp4, compat_tp4);
        EXPECT_NE(fn_single, fn_tp4) << "1xMI50 M=1 must be distinct from TP=4 M=1 for " << c.label;

        bool iq_c8 = false, compat_c8 = true;
        const auto inv_c8 = makeQwen4Inv(8, kQ8_0, kQ8_0, kQ8_0, bit64(c.r_gu), bit64(c.r_dn), 512, c.router_enc);
        const void *fn_c8 = resolveROCmGroupedVerifierHCFFNKernel(inv_c8, 9, 64, 60, iq_c8, compat_c8);
        EXPECT_NE(fn_single, fn_c8) << "1xMI50 M=1 must be distinct from Compact8 for " << c.label;
        if (fn_single_ref == nullptr)
            fn_single_ref = fn_single;
    }

    // 3. Predictor blk.40 homogeneous mixes (UD-Q4_K_XL Q5_K, UD-Q5_K_M Q6_K, Q8_0) stay off ShardGen across M=1,8 and TP=4/1.
    for (const int cb : std::array<int, 3>{kQ5K, kQ6K, kQ8_0})
    {
        for (const int cap : std::array<int, 2>{1, 8})
        {
            for (const int width : std::array<int, 2>{128, 512})
            {
                bool iq = false, compat = true;
                const auto inv = makeQwen4Inv(cap, cb, cb, cb, bit64(cb), bit64(cb), width, WeightEncoding::FP16);
                const void *fn = resolveROCmGroupedVerifierHCFFNKernel(inv, 9, 64, 60, iq, compat);
                ASSERT_NE(fn, nullptr) << "cb=" << cb << " cap=" << cap << " width=" << width;
                EXPECT_FALSE(compat) << "cb=" << cb << " cap=" << cap << " width=" << width;
            }
        }
    }

    // 4. Qwen4-35B-A3B ALL 20 quantized asymmetric routed pairs + mixed {Q4_K, Q5_K, Q6_K, Q8_0}
    //    HC_Up & Shared & blk.40 quantised injection stay off ShardGen across M=1 (TP=4 inline PeerPush + 1xMI50)
    //    and grouped M=8, and BF16 floating mixes route cleanly to ShardFloat (non-compat).
    {
        constexpr std::array<std::pair<int, int>, 20> kAll20Pairs{{
            {16, 15}, {17, 15}, {15, 14}, {15, 13}, {14, 13},
            {13, 12}, {13, 11}, {12, 11}, {12, 24}, {11, 24},
            {11, 5},  {24, 5},  {24, 7},  {5, 5},   {5, 7},
            {5, 8},   {7, 7},   {7, 8},   {8, 8},   {19, 19},
        }};
        for (const auto &[r_gu, r_dn] : kAll20Pairs)
        {
            for (const int hcu_cb : std::array<int, 4>{kQ4K, kQ5K, kQ6K, kQ8_0})
            {
                const int sh_cb = (hcu_cb == kQ4K) ? kQ5K : hcu_cb;
                // M=1 TP=4 inline PeerPush
                {
                    auto inv = makeQwen4Inv(1, kQ8_0, sh_cb, sh_cb, bit64(r_gu), bit64(r_dn), 128, WeightEncoding::FP16);
                    inv.hc.hc_up.quantised.codebook_id = static_cast<std::uint8_t>(hcu_cb);
                    bool iq = false, compat = true;
                    const void *fn = resolveROCmGroupedVerifierHCFFNKernel(inv, 9, 64, 60, iq, compat);
                    ASSERT_NE(fn, nullptr) << "M1 TP4 r_gu=" << r_gu << " r_dn=" << r_dn << " hcu=" << hcu_cb;
                    EXPECT_FALSE(compat) << "M1 TP4 r_gu=" << r_gu << " r_dn=" << r_dn << " hcu=" << hcu_cb;
                    EXPECT_TRUE(isROCmHCFFNM1TP4InlinePeerPushKernel(fn))
                        << "M1 TP4 inline PeerPush r_gu=" << r_gu << " r_dn=" << r_dn << " hcu=" << hcu_cb;
                }
                // M=1 1xMI50 (Fr=512)
                {
                    auto inv = makeQwen4Inv(1, kQ8_0, sh_cb, sh_cb, bit64(r_gu), bit64(r_dn), 512, WeightEncoding::FP16);
                    inv.hc.hc_up.quantised.codebook_id = static_cast<std::uint8_t>(hcu_cb);
                    bool iq = false, compat = true;
                    const void *fn = resolveROCmGroupedVerifierHCFFNKernel(inv, 9, 64, 60, iq, compat);
                    ASSERT_NE(fn, nullptr) << "M1 1x r_gu=" << r_gu << " r_dn=" << r_dn << " hcu=" << hcu_cb;
                    EXPECT_FALSE(compat) << "M1 1x r_gu=" << r_gu << " r_dn=" << r_dn << " hcu=" << hcu_cb;
                    EXPECT_FALSE(isROCmHCFFNM1TP4InlinePeerPushKernel(fn));
                }
                // Grouped M=8
                {
                    auto inv = makeQwen4Inv(8, kQ8_0, sh_cb, sh_cb, bit64(r_gu), bit64(r_dn), 128, WeightEncoding::FP16);
                    inv.hc.hc_up.quantised.codebook_id = static_cast<std::uint8_t>(hcu_cb);
                    bool iq = false, compat = true;
                    const void *fn = resolveROCmGroupedVerifierHCFFNKernel(inv, 9, 64, 60, iq, compat);
                    ASSERT_NE(fn, nullptr) << "M8 r_gu=" << r_gu << " r_dn=" << r_dn << " hcu=" << hcu_cb;
                    EXPECT_FALSE(compat) << "M8 r_gu=" << r_gu << " r_dn=" << r_dn << " hcu=" << hcu_cb;
                }
            }
        }
        // blk.40 quantised non-Q8 injection (Q4_K / Q5_K / Q6_K) stays off ShardGen
        for (const int cb : std::array<int, 3>{kQ4K, kQ5K, kQ6K})
        {
            auto inv = makeQwen4Inv(8, cb, cb, cb, bit64(cb), bit64(cb), 128, WeightEncoding::FP16);
            inv.hc.injection.encoding = WeightEncoding::NativeQuantised;
            inv.hc.injection.quantised.codebook_id = static_cast<std::uint8_t>(cb);
            bool iq = false, compat = true;
            const void *fn = resolveROCmGroupedVerifierHCFFNKernel(inv, 9, 64, 60, iq, compat);
            ASSERT_NE(fn, nullptr) << "blk.40 quant inj cb=" << cb;
            EXPECT_FALSE(compat) << "blk.40 quant inj cb=" << cb;
        }
        // BF16 floating routed + HC/Shared routes cleanly to ShardFloat (non-compat)
        {
            auto inv = makeQwen4Inv(8, kQ8_0, kQ8_0, kQ8_0, 0u, 0u, 128, WeightEncoding::FP16);
            inv.hc.hc_up.encoding = WeightEncoding::BF16;
            inv.hc.two_term_up = false;
            inv.shared_gate.encoding = WeightEncoding::BF16;
            inv.shared_up.encoding = WeightEncoding::BF16;
            inv.shared_down.encoding = WeightEncoding::BF16;
            inv.routed_weight_format = DeviceMoEWeightFormat::BF16;
            bool iq = false, compat = true;
            const void *fn = resolveROCmGroupedVerifierHCFFNKernel(inv, 9, 64, 60, iq, compat);
            ASSERT_NE(fn, nullptr);
            EXPECT_FALSE(compat);
        }
    }

    // 5. Qwen4-35B-A3B QSA Pre & Post (H=2048, R=256) stay off ShardGen across TP=4 (LocalQ=4, LocalKV=1)
    //    and 1xMI50 (LocalQ=16, LocalKV=2), both M=1 Compact1 and grouped M=8, including mixed hc_up and blk.40 inj.
    using namespace grouped_verifier_qsa;
    for (const std::pair<int, int> &heads : std::array<std::pair<int, int>, 2>{{{4, 1}, {16, 2}}})
    {
        const int local_q = heads.first;
        const int local_kv = heads.second;
        for (const std::uint8_t cb : std::array<std::uint8_t, 4>{19u, 8u, 7u, 5u})
        {
            for (const int cap : std::array<int, 2>{1, 8})
            {
                GroupedVerifierQSAPreInvocation pre{};
                pre.row_capacity = cap;
                pre.hc.hidden = 2048;
                pre.hc.low_rank = 256;
                pre.hc.hc_down.quantised.codebook_id = cb;
                pre.hc.hc_up.quantised.codebook_id = cb;
                pre.hc.injection.encoding = WeightEncoding::NativeQuantised;
                pre.hc.injection.quantised.codebook_id = cb;
                pre.has_qsa_indexer = true;
                pre.qsa_key.encoding = WeightEncoding::BF16;
                pre.has_query_proj = true;
                pre.qsa_query.encoding = WeightEncoding::BF16;
                pre.wq.quantised.codebook_id = cb;
                pre.wk.quantised.codebook_id = cb;
                pre.wv.quantised.codebook_id = cb;
                pre.local_q_heads = local_q;
                pre.local_kv_heads = local_kv;

                bool iq = false, compat = true;
                const void *fn_pre = resolveROCmGroupedVerifierQSAPreKernel(pre, iq, compat);
                EXPECT_NE(fn_pre, nullptr) << "Qwen4 QSA Pre lq=" << local_q << " lkv=" << local_kv << " cb=" << int(cb) << " cap=" << cap;
                EXPECT_FALSE(compat) << "Qwen4 QSA Pre fell into ShardGen lq=" << local_q << " lkv=" << local_kv << " cb=" << int(cb) << " cap=" << cap;

                GroupedVerifierQSAPostInvocation post{};
                post.row_capacity = cap;
                post.hidden = 2048;
                post.feature_dim = local_q * 256;
                post.wo.quantised.codebook_id = cb;
                bool iq_post = false, compat_post = true;
                const void *fn_post = resolveROCmGroupedVerifierQSAPostKernel(post, iq_post, compat_post);
                EXPECT_NE(fn_post, nullptr) << "Qwen4 QSA Post fd=" << post.feature_dim << " cb=" << int(cb) << " cap=" << cap;
                EXPECT_FALSE(compat_post) << "Qwen4 QSA Post fell into ShardGen fd=" << post.feature_dim << " cb=" << int(cb) << " cap=" << cap;
            }
        }
        // Mixed (hcd=Q8_0, hcu=Q4_K/Q6_K, qkv=Q5_K/Q6_K/Q8_0) QSA Pre mixes
        for (const auto &[hcu_cb, qkv_cb] : std::array<std::pair<std::uint8_t, std::uint8_t>, 5>{
                 {{5u, 7u}, {5u, 8u}, {5u, 5u}, {5u, 19u}, {8u, 7u}}})
        {
            GroupedVerifierQSAPreInvocation pre{};
            pre.row_capacity = 8;
            pre.hc.hidden = 2048;
            pre.hc.low_rank = 256;
            pre.hc.hc_down.quantised.codebook_id = 19u;
            pre.hc.hc_up.quantised.codebook_id = hcu_cb;
            pre.hc.injection.encoding = WeightEncoding::NativeQuantised;
            pre.hc.injection.quantised.codebook_id = 19u;
            pre.has_qsa_indexer = true;
            pre.qsa_key.encoding = WeightEncoding::BF16;
            pre.wq.quantised.codebook_id = qkv_cb;
            pre.wk.quantised.codebook_id = qkv_cb;
            pre.wv.quantised.codebook_id = qkv_cb;
            pre.local_q_heads = local_q;
            pre.local_kv_heads = local_kv;
            bool iq = false, compat = true;
            const void *fn_pre = resolveROCmGroupedVerifierQSAPreKernel(pre, iq, compat);
            EXPECT_NE(fn_pre, nullptr) << "Mixed QSA Pre hcu=" << int(hcu_cb) << " qkv=" << int(qkv_cb);
            EXPECT_FALSE(compat) << "Mixed QSA Pre fell into ShardGen hcu=" << int(hcu_cb) << " qkv=" << int(qkv_cb);
        }
    }
}

} // namespace
} // namespace llaminar2::rocm
