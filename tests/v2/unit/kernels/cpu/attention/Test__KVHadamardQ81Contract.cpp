/**
 * @file Test__KVHadamardQ81Contract.cpp
 * @brief Device-free ProductionTestPreflight proofs for the canonical Q8_1 KV Hadamard contract.
 *
 * Verifies the mathematical and policy invariants of `KVHadamardQ81Contract.h`:
 * - Exact orthogonality R^T(R x) == x and inner-product preservation (R q).(R k) == q.k
 *   across FullHead (H64/H128/H256) and SplitNoPE64 (RoPE prefix bitwise untouched,
 *   independent H64 blocks across [rotary_dim..head_dim)).
 * - Canonical policy resolution and QwenSparseNativeBankContract mismatch rejection
 *   (e.g., PreRotary K never admits FullHead).
 * - Canonical Q8_1Block encoding invariants (zero blocks, subnormals, saturation, sum_qs).
 * - Outlier quantization error reduction of Hadamard Q8_1 vs unrotated Q8_1.
 */
#include "kernels/common/KVHadamardQ81Contract.h"
#include "kernels/qwen4exp/QwenSparseNativeBankContract.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace llaminar2::kv_hadamard::test
{
namespace
{
    std::vector<float> makeDeterministicVector(int dim, std::uint32_t seed)
    {
        std::vector<float> out(static_cast<std::size_t>(dim), 0.0f);
        std::uint64_t state = static_cast<std::uint64_t>(seed) * 0x9e3779b97f4a7c15ull + 1ull;
        for (int i = 0; i < dim; ++i)
        {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            const std::uint32_t bits = static_cast<std::uint32_t>((state * 0x2545f4914f6cdd1dull) >> 40);
            const float u = static_cast<float>(bits) * (1.0f / 16777216.0f);
            out[static_cast<std::size_t>(i)] = (u * 2.0f - 1.0f) * 1.5f;
        }
        return out;
    }

    double dotFP64(const std::vector<float> &a, const std::vector<float> &b)
    {
        double acc = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i)
            acc += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        return acc;
    }
} // namespace

TEST(KVHadamardQ81Contract, FullHeadOrthogonalityAndInnerProductPreservation)
{
    for (int head_dim : {32, 64, 128, 256})
    {
        const auto q = makeDeterministicVector(head_dim, static_cast<std::uint32_t>(100 + head_dim));
        const auto k = makeDeterministicVector(head_dim, static_cast<std::uint32_t>(200 + head_dim));
        std::vector<float> rq(static_cast<std::size_t>(head_dim));
        std::vector<float> rk(static_cast<std::size_t>(head_dim));
        std::vector<float> roundtrip(static_cast<std::size_t>(head_dim));

        applyForwardHadamardHost(q.data(), rq.data(), head_dim, KVHadamardBasis::FullHead, 0);
        applyForwardHadamardHost(k.data(), rk.data(), head_dim, KVHadamardBasis::FullHead, 0);
        applyInverseHadamardHost(rq.data(), roundtrip.data(), head_dim, KVHadamardBasis::FullHead, 0);

        float max_rt_err = 0.0f;
        for (int i = 0; i < head_dim; ++i)
            max_rt_err = std::max(max_rt_err, std::fabs(roundtrip[i] - q[i]));
        EXPECT_LT(max_rt_err, 2.0e-6f) << "head_dim=" << head_dim;

        const double ref_dot = dotFP64(q, k);
        const double rot_dot = dotFP64(rq, rk);
        EXPECT_NEAR(rot_dot, ref_dot, 5.0e-5) << "head_dim=" << head_dim;
    }
}

TEST(KVHadamardQ81Contract, SplitNoPE64LeavesRotaryPrefixBitwiseUntouchedAndRotatesTail)
{
    struct Case
    {
        int head_dim;
        int rotary_dim;
    };
    const std::array<Case, 3> cases = {{{256, 64}, {128, 64}, {256, 128}}};
    for (const auto &c : cases)
    {
        const auto q = makeDeterministicVector(c.head_dim, static_cast<std::uint32_t>(300 + c.head_dim + c.rotary_dim));
        const auto k = makeDeterministicVector(c.head_dim, static_cast<std::uint32_t>(400 + c.head_dim + c.rotary_dim));
        std::vector<float> rq(static_cast<std::size_t>(c.head_dim));
        std::vector<float> rk(static_cast<std::size_t>(c.head_dim));
        std::vector<float> roundtrip(static_cast<std::size_t>(c.head_dim));

        applyForwardHadamardHost(q.data(), rq.data(), c.head_dim, KVHadamardBasis::SplitNoPE64, c.rotary_dim);
        applyForwardHadamardHost(k.data(), rk.data(), c.head_dim, KVHadamardBasis::SplitNoPE64, c.rotary_dim);

        // RoPE prefix [0..rotary_dim) MUST be bitwise untouched so read-time RoPE is exact.
        EXPECT_EQ(std::memcmp(q.data(), rq.data(), static_cast<std::size_t>(c.rotary_dim) * sizeof(float)), 0);
        EXPECT_EQ(std::memcmp(k.data(), rk.data(), static_cast<std::size_t>(c.rotary_dim) * sizeof(float)), 0);

        // NoPE tail [rotary_dim..head_dim) MUST actually be transformed.
        bool tail_changed = false;
        for (int i = c.rotary_dim; i < c.head_dim; ++i)
        {
            if (rq[static_cast<std::size_t>(i)] != q[static_cast<std::size_t>(i)])
                tail_changed = true;
        }
        EXPECT_TRUE(tail_changed);

        // Inverse recovers exact original vector (prefix bitwise identical, tail within FP32 RNE).
        applyInverseHadamardHost(rq.data(), roundtrip.data(), c.head_dim, KVHadamardBasis::SplitNoPE64, c.rotary_dim);
        EXPECT_EQ(std::memcmp(q.data(), roundtrip.data(), static_cast<std::size_t>(c.rotary_dim) * sizeof(float)), 0);
        for (int i = c.rotary_dim; i < c.head_dim; ++i)
            EXPECT_LT(std::fabs(roundtrip[static_cast<std::size_t>(i)] - q[static_cast<std::size_t>(i)]), 2.0e-6f);

        // Inner product is preserved across the full head.
        EXPECT_NEAR(dotFP64(rq, rk), dotFP64(q, k), 5.0e-5);
    }
}

TEST(KVHadamardQ81Contract, PolicyResolutionAndDirectReadCompatibility)
{
    // Value basis: FullHead for all power-of-2 head_dim >= 32.
    EXPECT_EQ(resolveKVHadamardValueBasis(32), KVHadamardBasis::FullHead);
    EXPECT_EQ(resolveKVHadamardValueBasis(64), KVHadamardBasis::FullHead);
    EXPECT_EQ(resolveKVHadamardValueBasis(128), KVHadamardBasis::FullHead);
    EXPECT_EQ(resolveKVHadamardValueBasis(256), KVHadamardBasis::FullHead);
    EXPECT_EQ(resolveKVHadamardValueBasis(96), KVHadamardBasis::None);
    EXPECT_EQ(resolveKVHadamardValueBasis(16), KVHadamardBasis::None);

    // Key basis: PostRotary -> FullHead; PreRotary -> SplitNoPE64 when NoPE >= 64 & 64-aligned.
    EXPECT_EQ(resolveKVHadamardKeyBasis(false, 256, 64), KVHadamardBasis::FullHead);
    EXPECT_EQ(resolveKVHadamardKeyBasis(true, 256, 64), KVHadamardBasis::SplitNoPE64);
    EXPECT_EQ(resolveKVHadamardKeyBasis(true, 128, 64), KVHadamardBasis::SplitNoPE64);
    EXPECT_EQ(resolveKVHadamardKeyBasis(true, 64, 64), KVHadamardBasis::None);
    EXPECT_EQ(resolveKVHadamardKeyBasis(true, 128, 96), KVHadamardBasis::None);
    EXPECT_EQ(resolveKVHadamardKeyBasis(true, 256, 0), KVHadamardBasis::SplitNoPE64);

    // Full policy checks: PreRotary with NoPE < 64 still rotates V with FullHead!
    const auto p_qfn_pre = resolveKVHadamardPolicy(true, true, true, 0.25f, 256);
    EXPECT_EQ(p_qfn_pre.k_basis, KVHadamardBasis::SplitNoPE64);
    EXPECT_EQ(p_qfn_pre.v_basis, KVHadamardBasis::FullHead);
    EXPECT_EQ(p_qfn_pre.rotary_dim, 64);

    const auto p_hd64_pre = resolveKVHadamardPolicy(true, true, true, 1.0f, 64);
    EXPECT_EQ(p_hd64_pre.k_basis, KVHadamardBasis::None);
    EXPECT_EQ(p_hd64_pre.v_basis, KVHadamardBasis::FullHead);

    // Direct PreRotary read MUST reject FullHead-encoded keys.
    EXPECT_FALSE(isCompatibleDirectKeyReadBasis(KVHadamardBasis::FullHead, true, 256, 64));
    EXPECT_TRUE(isCompatibleDirectKeyReadBasis(KVHadamardBasis::SplitNoPE64, true, 256, 64));
    EXPECT_TRUE(isCompatibleDirectKeyReadBasis(KVHadamardBasis::None, true, 64, 64));
    EXPECT_TRUE(isCompatibleDirectKeyReadBasis(KVHadamardBasis::FullHead, false, 256, 64));
    EXPECT_FALSE(isCompatibleDirectKeyReadBasis(KVHadamardBasis::SplitNoPE64, true, 256, 96));

    // Native bank contract enforces Q8_1 Hadamard geometry and role invariants.
    std::vector<Q8_1Block> k_storage(8 * 16);
    std::vector<Q8_1Block> v_storage(8 * 16);
    qwen4exp::QwenSparseNativeBank k_bank{};
    k_bank.codec = TensorType::Q8_1;
    k_bank.layout = qwen4exp::QwenSparseNativeLayout::TokenMajor;
    k_bank.data = k_storage.data();
    k_bank.head_stride_bytes = 8 * sizeof(Q8_1Block);
    k_bank.token_stride_bytes = 2 * 8 * sizeof(Q8_1Block);
    k_bank.q81_hadamard_basis = KVHadamardBasis::FullHead;
    k_bank.q81_hadamard_rotary_dim = 64;

    qwen4exp::QwenSparseNativeBank v_bank = k_bank;
    v_bank.data = v_storage.data();

    // FullHead on Key and Value banks is valid.
    EXPECT_NO_THROW((void)qwen4exp::native_bank::Binding::bind(
        k_bank, qwen4exp::detail::BankRole::Key, 2, 8));
    EXPECT_NO_THROW((void)qwen4exp::native_bank::Binding::bind(
        v_bank, qwen4exp::detail::BankRole::Value, 2, 8));

    // SplitNoPE64 on Key bank with rotary_dim=64 is valid, but MUST be rejected on Value bank!
    k_bank.q81_hadamard_basis = KVHadamardBasis::SplitNoPE64;
    EXPECT_NO_THROW((void)qwen4exp::native_bank::Binding::bind(
        k_bank, qwen4exp::detail::BankRole::Key, 2, 8));
    v_bank.q81_hadamard_basis = KVHadamardBasis::SplitNoPE64;
    EXPECT_THROW((void)qwen4exp::native_bank::Binding::bind(
                     v_bank, qwen4exp::detail::BankRole::Value, 2, 8),
                 std::invalid_argument);

    // Invalid SplitNoPE64 rotary_dim (not 64-aligned) MUST fail admission.
    k_bank.q81_hadamard_rotary_dim = 96;
    EXPECT_THROW((void)qwen4exp::native_bank::Binding::bind(
                     k_bank, qwen4exp::detail::BankRole::Key, 2, 8),
                 std::invalid_argument);
}

TEST(KVHadamardQ81Contract, CanonicalQ81BlockEdgeCasesAndOutlierErrorReduction)
{
    // 1. Exact zero block.
    std::array<float, 32> zeros{};
    Q8_1Block zblk{};
    quantizeQ81Block32Host(zeros.data(), zblk);
    EXPECT_EQ(zblk.d, 0u);
    EXPECT_EQ(zblk.sum_qs, 0);
    for (int i = 0; i < 32; ++i)
        EXPECT_EQ(zblk.qs[i], 0);

    // 2. Subnormal input does not produce NaN/Inf or zero scale.
    std::array<float, 32> tiny{};
    tiny[7] = 1.0e-30f;
    Q8_1Block tblk{};
    quantizeQ81Block32Host(tiny.data(), tblk);
    EXPECT_NE(tblk.d, 0u);
    EXPECT_TRUE(std::isfinite(decodeHalfExact(tblk.d)));

    // 3. Outlier-heavy 256-dim head: Hadamard Q8_1 sharply reduces reconstruction RMSE vs unrotated Q8_1.
    constexpr int kHeadDim = 256;
    auto head = makeDeterministicVector(kHeadDim, 777u);
    for (float &v : head)
        v *= 0.2f; // Normal bulk ~ [-0.3, 0.3]
    // Inject strong LLM-style channel outliers (typical K/V outlier structure).
    head[3] = 48.0f;
    head[71] = -55.0f;
    head[199] = 42.0f;

    std::vector<float> scratch(kHeadDim);
    std::vector<Q8_1Block> blocks_raw(kHeadDim / 32);
    std::vector<Q8_1Block> blocks_had(kHeadDim / 32);
    std::vector<float> recon_raw(kHeadDim);
    std::vector<float> recon_had(kHeadDim);

    quantizeHeadToQ81Host(head.data(), blocks_raw.data(), scratch.data(), kHeadDim, KVHadamardBasis::None, 0);
    quantizeHeadToQ81Host(head.data(), blocks_had.data(), scratch.data(), kHeadDim, KVHadamardBasis::FullHead, 0);
    dequantizeHeadFromQ81Host(blocks_raw.data(), recon_raw.data(), kHeadDim, KVHadamardBasis::None, 0);
    dequantizeHeadFromQ81Host(blocks_had.data(), recon_had.data(), kHeadDim, KVHadamardBasis::FullHead, 0);

    // Verify exact sum_qs on every emitted block.
    for (const auto &blk : blocks_had)
    {
        int sum = 0;
        for (int i = 0; i < 32; ++i)
            sum += static_cast<int>(blk.qs[i]);
        EXPECT_EQ(blk.sum_qs, static_cast<std::int16_t>(sum));
    }

    double sse_raw = 0.0;
    double sse_had = 0.0;
    for (int i = 0; i < kHeadDim; ++i)
    {
        const double er = static_cast<double>(recon_raw[i]) - static_cast<double>(head[i]);
        const double eh = static_cast<double>(recon_had[i]) - static_cast<double>(head[i]);
        sse_raw += er * er;
        sse_had += eh * eh;
    }
    const double rmse_raw = std::sqrt(sse_raw / kHeadDim);
    const double rmse_had = std::sqrt(sse_had / kHeadDim);
    EXPECT_LT(rmse_had * 3.0, rmse_raw)
        << "Expected >=3x RMSE reduction from Hadamard Q8_1 on outlier head; raw="
        << rmse_raw << " hadamard=" << rmse_had;
}

} // namespace llaminar2::kv_hadamard::test
