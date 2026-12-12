/**
 * @file Test__PrefillMInvariantProjectionPolicy.cpp
 * @brief Device-free admission contract for the typed M-invariant prefill arithmetic policy.
 *
 * The A1 boundary observation ("hc_head_mixes" at logical row 12977)
 * demonstrated bucket-width-dependent TF32 bytes from cuBLAS shape selection.
 * The production contract fix declares M-invariant fixed-order FP32 arithmetic
 * through a typed operator policy and the existing fixed stride-256 batched
 * body. These tests prove the admission gates device-free: only one plain CUDA
 * FP32 NxK transpose-B prefill projection with alpha=1/beta=0, M>1, no
 * epilogue, no verifier/decode-equivalent request, may set the policy; every
 * other combination is rejected before execution. The kernel-level byte
 * identity property across M is exercised in the CUDA integration suite.
 */
#include <gtest/gtest.h>
#include "execution/compute_stages/stages/GEMMStage.h"
#include "execution/compute_stages/stages/PrefillProjectionArithmetic.h"
#include "kernels/common/DeviceRequestRowRanges.h"
#include "tensors/Tensors.h"
#include "backends/DeviceId.h"
#include <stdexcept>

using namespace llaminar2;

namespace
{
    /** @brief Valid plain CUDA FP32 prefill projection parameters. */
    GEMMStage::Params validParams(int m, int n, int k, FP32Tensor &a, FP32Tensor &b, FP32Tensor &c,
        DeviceId device = DeviceId::cuda(0))
    {
        return GEMMStage::Params{
            .device_id = device,
            .A = &a,
            .B = &b,
            .C = &c,
            .m = m,
            .n = n,
            .k = k,
            .prefill_projection_arithmetic = PrefillProjectionArithmetic::MInvariantFixedOrder,
        };
    }
} // namespace

/** @test The valid plain CUDA FP32 prefill projection admits the policy. */
TEST(PrefillMInvariantProjectionPolicy, PlainCUDAFP32PrefillAdmits)
{
    constexpr int m = 256, n = 4, k = 16384;
    FP32Tensor a({static_cast<std::size_t>(m), static_cast<std::size_t>(k)}, DeviceId::cuda(0));
    FP32Tensor b({static_cast<std::size_t>(n), static_cast<std::size_t>(k)}, DeviceId::cuda(0));
    FP32Tensor c({static_cast<std::size_t>(m), static_cast<std::size_t>(n)}, DeviceId::cuda(0));
    auto params = validParams(m, n, k, a, b, c);
    EXPECT_NO_THROW(params.validate("GEMMStage"));
}

/** @test Keep all addresses constant across each policy toggle. Fixed rows
 * exercise the empty-variant guard; a live scope also tests the policy mix. */
TEST(PrefillMInvariantProjectionPolicy, HeadArithmeticSeparatesFixedAndLiveCaptureKeys)
{
    constexpr int m = 4, n = 4, k = 256;
    FP32Tensor a({m, k}), b({n, k}), c({m, n});
    BF16Tensor packed({n, k});
    int live = 3;
    for (auto policy : {PrefillProjectionArithmetic::MInvariantFixedOrder,
                        PrefillProjectionArithmetic::MInvariantDecodeOperands})
    {
        auto p = validParams(m, n, k, a, b, c);
        if (policy == PrefillProjectionArithmetic::MInvariantDecodeOperands) p.B = &packed;
        for (bool counted : {false, true})
        {
            if (counted) p.prefill_live_rows = DeviceRowRange::deviceCounted(m, &live);
            p.prefill_projection_arithmetic = policy;
            const auto signature = GEMMStage(p).graphCaptureVariantSignature();
            EXPECT_NE(signature, 0u);
            p.prefill_projection_arithmetic = PrefillProjectionArithmetic::Ordinary;
            EXPECT_NE(signature, GEMMStage(p).graphCaptureVariantSignature());
            p.prefill_projection_arithmetic = policy;
            EXPECT_EQ(signature, GEMMStage(p).graphCaptureVariantSignature());
        }
    }
}

/** @test M=1 serial decode is not ordinary prefill and is rejected. */
TEST(PrefillMInvariantProjectionPolicy, SerialDecodeM1Rejected)
{
    FP32Tensor a({1, 16384u}, DeviceId::cuda(0));
    FP32Tensor b({4u, 16384u}, DeviceId::cuda(0));
    FP32Tensor c({1, 4u}, DeviceId::cuda(0));
    auto params = validParams(1, 4, 16384, a, b, c);
    EXPECT_THROW(params.validate("GEMMStage"), std::runtime_error);
}

/** @test CPU and ROCm execution are not admitted by the typed policy. */
TEST(PrefillMInvariantProjectionPolicy, NonCUDADevicesRejected)
{
    constexpr int m = 256, n = 4, k = 16384;
    FP32Tensor a({static_cast<std::size_t>(m), static_cast<std::size_t>(k)}, DeviceId::cpu());
    FP32Tensor b({static_cast<std::size_t>(n), static_cast<std::size_t>(k)}, DeviceId::cpu());
    FP32Tensor c({static_cast<std::size_t>(m), static_cast<std::size_t>(n)}, DeviceId::cpu());
    auto params = validParams(m, n, k, a, b, c);
    params.device_id = DeviceId::cpu();
    EXPECT_THROW(params.validate("GEMMStage"), std::runtime_error);
    // ROCm: rebuild fresh tensors on the ROCm device (tensors are not assignable).
    FP32Tensor ra({static_cast<std::size_t>(m), static_cast<std::size_t>(k)}, DeviceId::rocm(0));
    FP32Tensor rb({static_cast<std::size_t>(n), static_cast<std::size_t>(k)}, DeviceId::rocm(0));
    FP32Tensor rc({static_cast<std::size_t>(m), static_cast<std::size_t>(n)}, DeviceId::rocm(0));
    auto rocmParams = validParams(m, n, k, ra, rb, rc, DeviceId::rocm(0));
    EXPECT_THROW(rocmParams.validate("GEMMStage"), std::runtime_error);
}

/** @test Alpha/beta, bias, gate and verifier request combinations are rejected. */
TEST(PrefillMInvariantProjectionPolicy, EpilogueAndVerifierCombinationsRejected)
{
    constexpr int m = 256, n = 4, k = 16384;
    FP32Tensor a({static_cast<std::size_t>(m), static_cast<std::size_t>(k)}, DeviceId::cuda(0));
    FP32Tensor b({static_cast<std::size_t>(n), static_cast<std::size_t>(k)}, DeviceId::cuda(0));
    FP32Tensor c({static_cast<std::size_t>(m), static_cast<std::size_t>(n)}, DeviceId::cuda(0));

    auto scaled = validParams(m, n, k, a, b, c);
    scaled.alpha = 0.5f;
    EXPECT_THROW(scaled.validate("GEMMStage"), std::runtime_error);

    auto biased = validParams(m, n, k, a, b, c);
    FP32Tensor bias({static_cast<std::size_t>(n)}, DeviceId::cuda(0));
    biased.bias_tensor = &bias;
    EXPECT_THROW(biased.validate("GEMMStage"), std::runtime_error);

    auto gated = validParams(m, n, k, a, b, c);
    gated.do_swiglu = true;
    EXPECT_THROW(gated.validate("GEMMStage"), std::runtime_error);

    auto verifier = validParams(m, n, k, a, b, c);
    verifier.force_decode_equivalent_verifier_prefill = true;
    EXPECT_THROW(verifier.validate("GEMMStage"), std::runtime_error);

    auto requested = validParams(m, n, k, a, b, c);
    requested.request_rows = DeviceRequestRowRanges::fullyActive(m);
    EXPECT_THROW(requested.validate("GEMMStage"), std::runtime_error);
}

/** @test Non-FP32 tensor types are rejected by the typed policy. */
TEST(PrefillMInvariantProjectionPolicy, NonFP32TensorsRejected)
{
    constexpr int m = 256, n = 4, k = 16384;
    FP32Tensor a({static_cast<std::size_t>(m), static_cast<std::size_t>(k)}, DeviceId::cuda(0));
    FP32Tensor b({static_cast<std::size_t>(n), static_cast<std::size_t>(k)}, DeviceId::cuda(0));
    FP32Tensor c({static_cast<std::size_t>(m), static_cast<std::size_t>(n)}, DeviceId::cuda(0));
    auto params = validParams(m, n, k, a, b, c);

    BF16Tensor bf16Weight({static_cast<std::size_t>(n), static_cast<std::size_t>(k)});
    params.B = &bf16Weight;
    EXPECT_THROW(params.validate("GEMMStage"), std::runtime_error);
}
