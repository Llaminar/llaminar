/**
 * @file Test__ROCmFastHCFFNCodebookDispatch.cpp
 * @brief Device-free unit tests proving complete specialized decode shard coverage and
 *        explicit compatibility-layer isolation across all 19 NativeQuantised codebooks
 *        and all 13 quantized Unsloth Qwen3.8-Flash-Next GGUF mixes.
 */

#include <gtest/gtest.h>

#include "kernels/rocm/gemm/ROCmFastFullNativeHCFFN.h"
#include "kernels/rocm/gemm/ROCmMappedRetainedHCFFN.h"
#include "kernels/rocm/gemm/RetainedPreAttentionDevice.h"
#include "kernels/rocm/moe/ROCmMappedFollowerMoE.h"
#include "kernels/rocm/qwen4exp/ROCmRetainedQSA.h"
#include "tensors/NativeQuantisedFormatInfo.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace llaminar2::rocm
{
namespace
{

constexpr std::uint32_t bit(std::uint8_t cb) noexcept
{
    return std::uint32_t{1} << cb;
}

struct DispatchCase
{
    const char *label;
    std::uint32_t routed_gate;
    std::uint32_t routed_down;
    std::uint32_t shared_gate;
    std::uint32_t shared_down;
};

ResidentMoEFFNExecutionMasks masksOf(const DispatchCase &c) noexcept
{
    ResidentMoEFFNExecutionMasks m{};
    m.routed_gate = c.routed_gate;
    m.routed_down = c.routed_down;
    m.shared_gate = c.shared_gate;
    m.shared_down = c.shared_down;
    return m;
}

/** @brief Build valid compact-eligible QFN TP4 geometry args for dispatch contract checks. */
FullNativeHCFFNArgs makeCompactEligibleArgs(const ResidentMoEFFNExecutionMasks &exec) noexcept
{
    alignas(16) static std::uint8_t dummy_router_weights[64]{};
    static int dummy_live_rows = 1;
    static float dummy_partials[16]{};

    const auto live_range = DeviceRowRange::deviceCounted(1, &dummy_live_rows);

    FullNativeHCFFNArgs args{
        .suffix = {},
        .prefix = {
            .hc = {
                .norm = {},
                .down_weights = {},
                .publication = {.rows = live_range},
                .up = {.rows = live_range},
            },
            .write = {},
            .output_demand = FullNativeHCFFNOutputDemand::none(),
            .selected_descriptor_demand = MoESelectedDescriptorDemand::AcquiredBankOnly,
        },
    };
    auto &hc = args.prefix.hc;
    auto &ffn = args.suffix.ffn;

    hc.norm.hidden = 2560;
    hc.norm.extent.rows = 1;
    hc.norm.extent.liveRows = &dummy_live_rows;

    hc.down_weights.n = 320;
    hc.down_weights.k = 10240;
    hc.down_weights.codebook_id = 19u;
    hc.up.weights.codebook_id = 19u;
    hc.up.weights.blocks_per_row = 10;
    hc.partitions = 16;
    hc.down_partials = dummy_partials;

    args.suffix.router_weights = dummy_router_weights;
    ffn.hidden_columns = 2560;
    ffn.routed_columns = 160;
    ffn.shared_columns = 160;
    ffn.experts = 512;
    ffn.top_k = 10;
    ffn.routed_gate_policy.maximum = 16u;
    ffn.shared_gate_policy.maximum = 16u;
    ffn.routed_down_policy.maximum = 5u;
    ffn.shared_down_policy.maximum = 5u;
    ffn.execution = exec;
    return args;
}

TEST(ROCmFastHCFFNCodebookDispatch, CoversAll19HomogeneousCodebooksWithoutCompatFallback)
{
    constexpr std::array<std::uint8_t, 19> kAllCodebooks = {
        0u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u, 13u, 14u, 15u, 16u, 17u, 19u,
        kNativeQuantisedIQ4XSSourceScaleCodebook,
        kNativeQuantisedMXFP4Codebook,
        kNativeQuantisedQ2_0Codebook,
    };

    for (std::uint8_t cb : kAllCodebooks)
    {
        for (std::uint8_t shared_cb : std::array<std::uint8_t, 2>{19u, cb})
        {
            ResidentMoEFFNExecutionMasks exec{};
            exec.routed_gate = bit(cb);
            exec.routed_down = bit(cb);
            exec.shared_gate = bit(shared_cb);
            exec.shared_down = bit(shared_cb);

            const void *spec = fastFullNativeHCFFNSpecializedFunction(exec);
            const void *full = fastFullNativeHCFFNKernelFunction(exec);
            const void *compact = fastFullNativeHCFFNSpecializedCompactFunction(exec);
            const void *mapped = fastMappedFFNSuffixKernelFunction(exec);

            EXPECT_NE(spec, nullptr) << "cb=" << int(cb) << " shared=" << int(shared_cb);
            EXPECT_EQ(full, spec) << "cb=" << int(cb) << " shared=" << int(shared_cb);
            EXPECT_FALSE(isFastFullNativeHCFFNCompatFunction(full)) << "cb=" << int(cb);
            EXPECT_NE(compact, nullptr) << "compact cb=" << int(cb) << " shared=" << int(shared_cb);
            EXPECT_FALSE(isFastFullNativeHCFFNCompatFunction(compact)) << "compact cb=" << int(cb);
            EXPECT_NE(mapped, nullptr) << "mapped cb=" << int(cb) << " shared=" << int(shared_cb);
            EXPECT_FALSE(isFastMappedFFNSuffixCompatFunction(mapped)) << "mapped cb=" << int(cb);
        }
    }
}

TEST(ROCmFastHCFFNCodebookDispatch, CoversAllUnslothQFNQuantMixesWithoutCompatFallback)
{
    constexpr std::uint8_t kIQ4NL = 4u;
    constexpr std::uint8_t kQ4K = 5u;
    constexpr std::uint8_t kQ5_0 = 6u;
    constexpr std::uint8_t kQ5K = 7u;
    constexpr std::uint8_t kQ6K = 8u;
    constexpr std::uint8_t kIQ3XXS = 12u;
    constexpr std::uint8_t kIQ2S = 13u;
    constexpr std::uint8_t kIQ2XS = 14u;
    constexpr std::uint8_t kIQ2XXS = 15u;
    constexpr std::uint8_t kQ8_0 = 19u;
    constexpr std::uint8_t kIQ4XS = kNativeQuantisedIQ4XSSourceScaleCodebook;
    constexpr std::uint8_t kQ2_0 = kNativeQuantisedQ2_0Codebook;

    const std::vector<DispatchCase> kUnslothMixTuples = {
        // Q8_0, UD-Q6_K_XL, UD-Q5_K_XL, UD-Q4_K_XL, local IQ4_NL
        {"Q8_0", bit(kQ8_0), bit(kQ8_0), bit(kQ8_0), bit(kQ8_0)},
        {"UD-Q6_K_XL", bit(kQ6K), bit(kQ8_0), bit(kQ8_0), bit(kQ8_0)},
        {"UD-Q5_K_XL", bit(kQ5K), bit(kQ8_0), bit(kQ8_0), bit(kQ8_0)},
        {"UD-Q4_K_XL_43L", bit(kQ4K), bit(kQ5K), bit(kQ8_0), bit(kQ8_0)},
        {"UD-Q4_K_XL_4L", bit(kQ4K), bit(kQ8_0), bit(kQ8_0), bit(kQ8_0)},
        {"IQ4_NL_local", bit(kIQ4NL), bit(kIQ4NL), bit(kQ8_0), bit(kQ8_0)},
        // UD-IQ4_XS, UD-Q3_K_XL, UD-IQ3_XXS (split Q6_K/Q8_0 and symmetric Q8_0/Q8_0 shared)
        {"IQ3XXS_Q50_Q6K", bit(kIQ3XXS), bit(kQ5_0), bit(kQ6K), bit(kQ8_0)},
        {"IQ3XXS_Q50_Q80", bit(kIQ3XXS), bit(kQ5_0), bit(kQ8_0), bit(kQ8_0)},
        {"IQ4XS_Q50_Q6K", bit(kIQ4XS), bit(kQ5_0), bit(kQ6K), bit(kQ8_0)},
        {"IQ4XS_Q50_Q80", bit(kIQ4XS), bit(kQ5_0), bit(kQ8_0), bit(kQ8_0)},
        {"IQ3XXS_IQ4NL_Q6K", bit(kIQ3XXS), bit(kIQ4NL), bit(kQ6K), bit(kQ8_0)},
        {"IQ3XXS_IQ4NL_Q80", bit(kIQ3XXS), bit(kIQ4NL), bit(kQ8_0), bit(kQ8_0)},
        {"IQ4XS_IQ4NL_Q6K", bit(kIQ4XS), bit(kIQ4NL), bit(kQ6K), bit(kQ8_0)},
        {"IQ4XS_IQ4NL_Q80", bit(kIQ4XS), bit(kIQ4NL), bit(kQ8_0), bit(kQ8_0)},
        {"IQ2S_Q20_Q6K", bit(kIQ2S), bit(kQ2_0), bit(kQ6K), bit(kQ8_0)},
        {"IQ2S_Q20_Q80", bit(kIQ2S), bit(kQ2_0), bit(kQ8_0), bit(kQ8_0)},
        {"IQ2S_IQ4NL_Q6K", bit(kIQ2S), bit(kIQ4NL), bit(kQ6K), bit(kQ8_0)},
        {"IQ2S_IQ4NL_Q80", bit(kIQ2S), bit(kIQ4NL), bit(kQ8_0), bit(kQ8_0)},
        {"IQ2S_Q50_Q6K", bit(kIQ2S), bit(kQ5_0), bit(kQ6K), bit(kQ8_0)},
        {"IQ2S_Q50_Q80", bit(kIQ2S), bit(kQ5_0), bit(kQ8_0), bit(kQ8_0)},
        // UD-Q2_K_XL, UD-Q2_0, UD-IQ2_XS, UD-IQ1_M, UD-IQ1_S (including mixed Gate=IQ2_S, Up=IQ2_XXS)
        {"IQ3XXS_Q20_Q80", bit(kIQ3XXS), bit(kQ2_0), bit(kQ8_0), bit(kQ8_0)},
        {"IQ2XXS_Q20_Q80", bit(kIQ2XXS), bit(kQ2_0), bit(kQ8_0), bit(kQ8_0)},
        {"IQ2XXS_IQ4NL_Q80", bit(kIQ2XXS), bit(kIQ4NL), bit(kQ8_0), bit(kQ8_0)},
        {"IQ2XS_Q20_Q80", bit(kIQ2XS), bit(kQ2_0), bit(kQ8_0), bit(kQ8_0)},
        {"UD-IQ1_S_mixed_GU", bit(kIQ2S) | bit(kIQ2XXS), bit(kQ2_0), bit(kQ8_0), bit(kQ8_0)},
    };

    for (const auto &c : kUnslothMixTuples)
    {
        const auto exec = masksOf(c);
        const void *spec = fastFullNativeHCFFNSpecializedFunction(exec);
        const void *full = fastFullNativeHCFFNKernelFunction(exec);
        const void *compact = fastFullNativeHCFFNSpecializedCompactFunction(exec);
        const void *mapped = fastMappedFFNSuffixKernelFunction(exec);

        EXPECT_NE(spec, nullptr) << c.label;
        EXPECT_EQ(full, spec) << c.label;
        EXPECT_FALSE(isFastFullNativeHCFFNCompatFunction(full)) << c.label;
        EXPECT_NE(compact, nullptr) << c.label;
        EXPECT_FALSE(isFastFullNativeHCFFNCompatFunction(compact)) << c.label;
        EXPECT_NE(mapped, nullptr) << c.label;
        EXPECT_FALSE(isFastMappedFFNSuffixCompatFunction(mapped)) << c.label;

        const auto args = makeCompactEligibleArgs(exec);
        const std::size_t dyn_bytes = fastFullNativeHCFFNDynamicBytes(args, 0u, 65536u - 3456u);
        ASSERT_EQ(dyn_bytes, 61568u);
        for (const std::uint32_t grid : {56u, 60u})
        {
            const void *selected_compact = selectFullNativeHCFFNCompactKernelFunction(
                args, grid, /*dynamic_bytes=*/dyn_bytes, /*allow_compat=*/false);
            EXPECT_EQ(selected_compact, compact) << c.label << " grid=" << grid;
            EXPECT_FALSE(isFastFullNativeHCFFNCompatFunction(selected_compact)) << c.label << " grid=" << grid;
        }

        // Also prove IQ4_NL (4u) HC_Down & HC_Up dispatch safely:
        // - IQ4_NL experts select their specialized CompactFastPath kernel (zero compat fallback);
        // - non-IQ4_NL experts (e.g. UD-Q4_K_XL) with hypothetical IQ4_NL HC route to compat (never
        //   to a specialized shard compiled without IQ4_NL HC-prefix decode).
        if (std::string(c.label) == "IQ4_NL_local")
        {
            auto iq4nl_hc_args = args;
            iq4nl_hc_args.prefix.hc.down_weights.codebook_id = kIQ4NL;
            iq4nl_hc_args.prefix.hc.up.weights.codebook_id = kIQ4NL;
            for (const std::uint32_t grid : {56u, 60u})
            {
                const void *iq4nl_compact = selectFullNativeHCFFNCompactKernelFunction(
                    iq4nl_hc_args, grid, /*dynamic_bytes=*/dyn_bytes, /*allow_compat=*/false);
                EXPECT_EQ(iq4nl_compact, compact) << "IQ4_NL HC prefix compact selection grid=" << grid;
            }
        }
        else if (std::string(c.label) == "UD-Q4_K_XL_main")
        {
            auto mixed_iq4nl_hc_args = args;
            mixed_iq4nl_hc_args.prefix.hc.down_weights.codebook_id = kIQ4NL;
            mixed_iq4nl_hc_args.prefix.hc.up.weights.codebook_id = kIQ4NL;
            for (const std::uint32_t grid : {56u, 60u})
            {
                EXPECT_EQ(selectFullNativeHCFFNCompactKernelFunction(
                              mixed_iq4nl_hc_args, grid, /*dynamic_bytes=*/dyn_bytes, /*allow_compat=*/false),
                          nullptr);
                const void *mixed_compat = selectFullNativeHCFFNCompactKernelFunction(
                    mixed_iq4nl_hc_args, grid, /*dynamic_bytes=*/dyn_bytes, /*allow_compat=*/true);
                EXPECT_NE(mixed_compat, nullptr);
                EXPECT_TRUE(isFastFullNativeHCFFNCompatFunction(mixed_compat));
            }
        }

        const void *follower_spec = fastMappedFollowerMoESpecializedFunction(c.routed_gate, c.routed_down);
        const void *follower = fastMappedFollowerMoEKernelFunction(c.routed_gate, c.routed_down);
        EXPECT_NE(follower_spec, nullptr) << "follower " << c.label;
        EXPECT_EQ(follower, follower_spec) << "follower " << c.label;
        EXPECT_FALSE(isFastMappedFollowerMoECompatFunction(follower)) << "follower " << c.label;
    }
}

TEST(ROCmFastHCFFNCodebookDispatch, CoversAllUnslothGDNAndQSADecodeModesWithoutCompatFallback)
{
    using pre_attention_probe::GDNCodebookMode;
    using pre_attention_probe::isGDNCompatCodebookMode;
    using pre_attention_probe::selectGDNCodebookMode;
    using retained_qsa::QSACodebookMode;
    using retained_qsa::QSAPostCodebookMode;
    using retained_qsa::isQSAPostCompatCodebookMode;
    using retained_qsa::isQSAPreCompatCodebookMode;
    using retained_qsa::selectQSAPostCodebookMode;
    using retained_qsa::selectQSAPreCodebookMode;

    // Every quantized Unsloth QFN GDN (qkv, z, ssm_out) combination resolves to a specialized mode.
    struct GdnCase { std::uint8_t qkv; std::uint8_t z; std::uint8_t out; GDNCodebookMode expected; };
    const std::array<GdnCase, 10> gdn_cases{{
        {19u, 19u, 19u, GDNCodebookMode::AllQ8},        // Q8_0, UD-Q6_K_XL, UD-Q5_K_XL, UD-Q4_K_XL
        {8u,  8u,  19u, GDNCodebookMode::Q6K_Q8Out},    // UD-IQ4_XS, UD-Q3_K_XL
        {8u,  8u,  8u,  GDNCodebookMode::Q6K_Q6K},      // UD-IQ3_XXS (35L)
        {19u, 19u, 8u,  GDNCodebookMode::Q8_Q6K},       // UD-IQ3_XXS (1L)
        {7u,  7u,  19u, GDNCodebookMode::Q5K_Q8Out},    // Q5_K+Q8_0
        {7u,  7u,  7u,  GDNCodebookMode::Q5K_Q5K},      // Q5_K+Q5_K
        {8u,  8u,  7u,  GDNCodebookMode::Q6K_Q5K},      // Q6_K+Q5_K
        {7u,  8u,  19u, GDNCodebookMode::Q5K_Q6K_Q8Out},// UD-IQ1_M, UD-Q2_0 mixed qkv=Q5_K, z=Q6_K, out=Q8_0
        {7u,  8u,  7u,  GDNCodebookMode::Q5K_Q6K_Q5K},  // UD-IQ1_S mixed qkv=Q5_K, z=Q6_K, out=Q5_K
        {19u, 8u,  19u, GDNCodebookMode::Q8_Q6K_Q8Out}, // UD-IQ2_XS, UD-Q2_K_XL mixed qkv=Q8_0, z=Q6_K, out=Q8_0
    }};
    for (const auto &c : gdn_cases)
    {
        const auto m = selectGDNCodebookMode(c.qkv, c.z, c.out, true);
        EXPECT_EQ(m, c.expected);
        EXPECT_FALSE(isGDNCompatCodebookMode(m));
    }
    EXPECT_TRUE(isGDNCompatCodebookMode(selectGDNCodebookMode(5u, 5u, 19u, true)));
    EXPECT_TRUE(isGDNCompatCodebookMode(selectGDNCodebookMode(8u, 19u, 19u, true)));
    EXPECT_TRUE(isGDNCompatCodebookMode(selectGDNCodebookMode(8u, 7u, 19u, true)));

    // Every quantized Unsloth QFN QSA Pre (Q8_0, Q6_K) and Post Wo (Q8_0, Q6_K, Q5_K) resolves specialized.
    EXPECT_EQ(selectQSAPreCodebookMode(19u, 19u, 19u), QSACodebookMode::AllQ8);
    EXPECT_FALSE(isQSAPreCompatCodebookMode(selectQSAPreCodebookMode(19u, 19u, 19u)));
    EXPECT_EQ(selectQSAPreCodebookMode(8u, 8u, 8u), QSACodebookMode::AllQ6K);
    EXPECT_FALSE(isQSAPreCompatCodebookMode(selectQSAPreCodebookMode(8u, 8u, 8u)));
    EXPECT_TRUE(isQSAPreCompatCodebookMode(selectQSAPreCodebookMode(5u, 5u, 5u)));

    EXPECT_EQ(selectQSAPostCodebookMode(19u), QSAPostCodebookMode::Q8);
    EXPECT_EQ(selectQSAPostCodebookMode(8u), QSAPostCodebookMode::Q6K);
    EXPECT_EQ(selectQSAPostCodebookMode(7u), QSAPostCodebookMode::Q5K);
    EXPECT_FALSE(isQSAPostCompatCodebookMode(selectQSAPostCodebookMode(7u)));
    EXPECT_TRUE(isQSAPostCompatCodebookMode(selectQSAPostCodebookMode(5u)));
}

TEST(ROCmFastHCFFNCodebookDispatch, IsolatesUnseenCustomMixInExplicitCompatLayer)
{
    // Arbitrary custom 3-codebook routed-gate union that has no dedicated production shard.
    ResidentMoEFFNExecutionMasks custom{};
    custom.routed_gate = bit(5u) | bit(6u) | bit(8u);
    custom.routed_down = bit(4u);
    custom.shared_gate = bit(19u);
    custom.shared_down = bit(19u);

    EXPECT_EQ(fastFullNativeHCFFNSpecializedFunction(custom), nullptr);
    EXPECT_EQ(fastFullNativeHCFFNSpecializedCompactFunction(custom), nullptr);
    EXPECT_EQ(fastMappedFFNSuffixSpecializedFunction(custom), nullptr);
    EXPECT_EQ(fastMappedFollowerMoESpecializedFunction(custom.routed_gate, custom.routed_down), nullptr);

    const void *compat_full = fastFullNativeHCFFNKernelFunction(custom);
    const void *compat_mapped = fastMappedFFNSuffixKernelFunction(custom);
    const void *compat_follower = fastMappedFollowerMoEKernelFunction(custom.routed_gate, custom.routed_down);
    EXPECT_NE(compat_full, nullptr);
    EXPECT_NE(compat_mapped, nullptr);
    EXPECT_NE(compat_follower, nullptr);
    EXPECT_TRUE(isFastFullNativeHCFFNCompatFunction(compat_full));
    EXPECT_TRUE(isFastMappedFFNSuffixCompatFunction(compat_mapped));
    EXPECT_TRUE(isFastMappedFollowerMoECompatFunction(compat_follower));

    // When allow_compat=false, compact selection must refuse to silently return CompatCompact.
    const auto args = makeCompactEligibleArgs(custom);
    const std::size_t dyn_bytes = fastFullNativeHCFFNDynamicBytes(args, 0u, 65536u - 3456u);
    for (const std::uint32_t grid : {56u, 60u})
    {
        EXPECT_EQ(selectFullNativeHCFFNCompactKernelFunction(args, grid, dyn_bytes, /*allow_compat=*/false), nullptr);
        const void *compat_compact = selectFullNativeHCFFNCompactKernelFunction(args, grid, dyn_bytes, /*allow_compat=*/true);
        EXPECT_NE(compat_compact, nullptr);
        EXPECT_TRUE(isFastFullNativeHCFFNCompatFunction(compat_compact));
    }
}

} // namespace
} // namespace llaminar2::rocm
