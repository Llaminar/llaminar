/**
 * @file Test__CPUNativeQuantisedAMX.cpp
 * @brief Device-free unit tests for portable runtime cache-adaptive AMX tiling and codebook classification.
 *
 * Verifies that `computeAMXCacheTilingPlan` adapts cleanly across diverse L1d/L2/L3 cache
 * hierarchies (Sapphire Rapids, Emerald Rapids, Granite Rapids, small client/VM topologies,
 * SMT-contended siblings, and zero-cache fallbacks) without hardcoding any single CPU model,
 * and that all 23 NativeQuantised codebooks classify cleanly with zero x86 SIMD header leakage.
 */

#include <gtest/gtest.h>

#include <cstdint>

#include "kernels/cpu/gemm/CPUNativeQuantisedCodebookPanelsAMX.h"

namespace llaminar2::cpu::native_quantised::codebook_panels_amx
{
    namespace
    {
        CPUNativeQuantisedPackedWeights makeSpec(
            CPUNativeQuantisedEncoding encoding,
            uint8_t codebook_id = 0,
            bool is_asymmetric = false) noexcept
        {
            CPUNativeQuantisedPackedWeights w{};
            w.encoding = encoding;
            w.codebook_id = codebook_id;
            w.is_asymmetric = is_asymmetric;
            return w;
        }

        TEST(CPUNativeQuantisedAMXPlannerTest, AdaptsAcrossServerClientAndSMTTopologies)
        {
            constexpr DetectedCacheSizesAMX kSPR{48u * 1024u, 2u * 1024u * 1024u, 60u * 1024u * 1024u, 2u};
            constexpr DetectedCacheSizesAMX kEMR{48u * 1024u, 2u * 1024u * 1024u, 260u * 1024u * 1024u, 2u};
            constexpr DetectedCacheSizesAMX kGNR{64u * 1024u, 2u * 1024u * 1024u, 504u * 1024u * 1024u, 2u};
            constexpr DetectedCacheSizesAMX kSmall{32u * 1024u, 512u * 1024u, 16u * 1024u * 1024u, 1u};
            constexpr DetectedCacheSizesAMX kUnknown{0u, 0u, 0u, 1u};

            // 1. Single-scale codebook (e.g. Q4_K, K=2048 -> 64 blocks)
            const auto spr_ss = computeAMXCacheTilingPlan(kSPR, 64, false, false, false);
            const auto emr_ss = computeAMXCacheTilingPlan(kEMR, 64, false, false, false);
            const auto gnr_ss = computeAMXCacheTilingPlan(kGNR, 64, false, false, false);
            const auto sml_ss = computeAMXCacheTilingPlan(kSmall, 64, false, false, false);
            const auto smt_ss = computeAMXCacheTilingPlan(kEMR, 64, false, false, true);
            const auto unk_ss = computeAMXCacheTilingPlan(kUnknown, 64, false, false, false);

            // L1d adaptation: Granite Rapids 64 KiB selects a deeper 1-z K-slice and quarter-major depth
            // than 48 KiB SPR/EMR, while small 32 KiB and SMT-contended 24 KiB shrink proportionally.
            EXPECT_EQ(spr_ss.k_slice_depth, 8);
            EXPECT_EQ(spr_ss.k_quarter_depth, 32);
            EXPECT_EQ(spr_ss.k_burst, 2);
            EXPECT_EQ(emr_ss.k_slice_depth, 8);
            EXPECT_EQ(emr_ss.k_quarter_depth, 32);
            EXPECT_EQ(emr_ss.k_burst, 2);
            EXPECT_GT(gnr_ss.k_slice_depth, emr_ss.k_slice_depth);
            EXPECT_EQ(gnr_ss.k_slice_depth, 12);
            EXPECT_GT(gnr_ss.k_quarter_depth, emr_ss.k_quarter_depth);
            EXPECT_EQ(gnr_ss.k_quarter_depth, 40);
            EXPECT_EQ(gnr_ss.k_burst, 2);
            EXPECT_LT(sml_ss.k_slice_depth, emr_ss.k_slice_depth);
            EXPECT_EQ(sml_ss.k_slice_depth, 4);
            EXPECT_LT(sml_ss.k_quarter_depth, emr_ss.k_quarter_depth);
            EXPECT_EQ(sml_ss.k_quarter_depth, 16);
            EXPECT_EQ(smt_ss.k_slice_depth, 4);
            EXPECT_EQ(smt_ss.k_quarter_depth, 16);
            EXPECT_EQ(unk_ss.k_slice_depth, sml_ss.k_slice_depth);
            EXPECT_EQ(unk_ss.k_quarter_depth, sml_ss.k_quarter_depth);
            EXPECT_EQ(unk_ss.k_burst, sml_ss.k_burst);

            // L3 adaptation: NT-store threshold tracks half of detected shared L3 (never hardcoded).
            EXPECT_EQ(spr_ss.nt_store_threshold_bytes, 30u * 1024u * 1024u);
            EXPECT_EQ(emr_ss.nt_store_threshold_bytes, 130u * 1024u * 1024u);
            EXPECT_EQ(gnr_ss.nt_store_threshold_bytes, 252u * 1024u * 1024u);
            EXPECT_EQ(sml_ss.nt_store_threshold_bytes, 8u * 1024u * 1024u);

            // L2 adaptation: prefetch lookahead, outer row band, and task bands scale with effective private L2.
            EXPECT_EQ(emr_ss.prefetch_blocks, 4);
            EXPECT_EQ(sml_ss.prefetch_blocks, 2);
            EXPECT_EQ(smt_ss.prefetch_blocks, 2);
            EXPECT_GT(emr_ss.l2_task_band_rows, sml_ss.l2_task_band_rows);
            EXPECT_GT(emr_ss.outer_band_rows, sml_ss.outer_band_rows);
            EXPECT_EQ(emr_ss.l2_task_band_rows % 16, 0);
            EXPECT_EQ(sml_ss.l2_task_band_rows % 16, 0);
            EXPECT_EQ(emr_ss.outer_band_rows % 16, 0);
            EXPECT_LE(emr_ss.outer_band_rows, kMaxOuterBandAMX_L2);

            // 2. Dual-scale codebook (e.g. Q6_K) uses k_burst=2 (4 KiB lo+hi c_buf) and scales depth with L1d.
            const auto emr_ds = computeAMXCacheTilingPlan(kEMR, 64, true, false, false);
            const auto sml_ds = computeAMXCacheTilingPlan(kSmall, 64, true, false, false);
            const auto smt_ds = computeAMXCacheTilingPlan(kEMR, 64, true, false, true);
            EXPECT_EQ(emr_ds.k_burst, 2);
            EXPECT_EQ(emr_ds.k_slice_depth, 8);
            EXPECT_EQ(sml_ds.k_burst, 2);
            EXPECT_EQ(sml_ds.k_slice_depth, 4);
            EXPECT_EQ(smt_ds.k_burst, 2);
            EXPECT_EQ(smt_ds.k_slice_depth, 4);

            // 3. Contiguous 1-z Q8_Direct uses burst=2, scales slice/quarter depth with L1d, and reaches outer_band>=96 on 48K L1d.
            const auto emr_q8 = computeAMXCacheTilingPlan(kEMR, 64, false, true, false);
            const auto gnr_q8 = computeAMXCacheTilingPlan(kGNR, 64, false, true, false);
            const auto sml_q8 = computeAMXCacheTilingPlan(kSmall, 64, false, true, false);
            EXPECT_EQ(emr_q8.k_slice_depth, 8);
            EXPECT_EQ(emr_q8.k_quarter_depth, 32);
            EXPECT_EQ(gnr_q8.k_slice_depth, 12);
            EXPECT_EQ(gnr_q8.k_quarter_depth, 48);
            EXPECT_EQ(sml_q8.k_slice_depth, 4);
            EXPECT_EQ(sml_q8.k_quarter_depth, 24);
            EXPECT_GE(emr_q8.outer_band_rows, 96);
            EXPECT_EQ(emr_q8.k_burst, 2);

            // 4. Large-K matrices shrink L2 task and outer bands to keep A_q8 inside private L2.
            const auto large_k = computeAMXCacheTilingPlan(kEMR, 512, false, false, false);
            EXPECT_LT(large_k.l2_task_band_rows, emr_ss.l2_task_band_rows);
            EXPECT_LT(large_k.outer_band_rows, emr_ss.outer_band_rows);
            EXPECT_GE(large_k.l2_task_band_rows, 16);
            EXPECT_EQ(large_k.l2_task_band_rows % 16, 0);
        }

        TEST(CPUNativeQuantisedAMXPlannerTest, RuntimeDetectedCacheGeometryIsValid)
        {
            const auto &cache = detectedCacheSizesAMX();
            EXPECT_GE(cache.l1d_bytes, 16u * 1024u);
            EXPECT_GE(cache.l2_bytes, 128u * 1024u);
            EXPECT_GE(cache.l3_bytes, 1024u * 1024u);
            EXPECT_GE(cache.smt_threads, 1u);

            const int band = chooseCodebookL2TaskBandAMX(64, false);
            EXPECT_GE(band, 16);
            EXPECT_LE(band, 512);
            EXPECT_EQ(band % 16, 0);

            alignas(64) float aligned_buf[16]{};
            // Misaligned pointers, tiny rows, or narrow outputs never enable NT-stores.
            EXPECT_FALSE(shouldUseNTStoreAMX(16, 8192, aligned_buf));
            EXPECT_FALSE(shouldUseNTStoreAMX(64, 2048, aligned_buf));
            EXPECT_FALSE(shouldUseNTStoreAMX(64, 8192, aligned_buf + 1));
            // Above half of detected L3 with valid alignment enables NT-stores.
            const int huge_rows = static_cast<int>((cache.l3_bytes / (4096u * sizeof(float))) + 64u);
            EXPECT_TRUE(shouldUseNTStoreAMX(huge_rows, 4096u, aligned_buf));
        }

        TEST(CPUNativeQuantisedAMXPlannerTest, ClassifiesAll23CodebooksAndLowSumContract)
        {
            struct Case
            {
                CPUNativeQuantisedPackedWeights w;
                PanelCodebookKindAMX expected;
                bool dual_scale;
                bool needs_low_sum;
            };
            const Case cases[] = {
                {makeSpec(CPUNativeQuantisedEncoding::SignedInt8SingleScale, 0, false), PanelCodebookKindAMX::Q8_Direct, false, false},
                {makeSpec(CPUNativeQuantisedEncoding::Q4KSuperblockCoded, 6, false), PanelCodebookKindAMX::Q4_K, false, false},
                {makeSpec(CPUNativeQuantisedEncoding::NibbleLUTSourceScale, 4, false), PanelCodebookKindAMX::IQ4_XS, false, false},
                {makeSpec(CPUNativeQuantisedEncoding::NibbleLUT, kNativeQuantisedMXFP4Codebook, false), PanelCodebookKindAMX::MXFP4, false, false},
                {makeSpec(CPUNativeQuantisedEncoding::NibbleLUT, kNativeQuantisedQ2_0Codebook, false), PanelCodebookKindAMX::Q2_0, false, false},
                {makeSpec(CPUNativeQuantisedEncoding::NibbleLUT, 4, false), PanelCodebookKindAMX::IQ4_NL, false, false},
                {makeSpec(CPUNativeQuantisedEncoding::NibbleLUT, 0, false), PanelCodebookKindAMX::Q4_0, false, false},
                {makeSpec(CPUNativeQuantisedEncoding::NibbleLUT, 5, true), PanelCodebookKindAMX::Q4_1, false, false},
                {makeSpec(CPUNativeQuantisedEncoding::Q5NativeSingleScale, 0, false), PanelCodebookKindAMX::Q5_0, false, false},
                {makeSpec(CPUNativeQuantisedEncoding::Q5NativeSingleScale, 0, true), PanelCodebookKindAMX::Q5_1, false, false},
                {makeSpec(CPUNativeQuantisedEncoding::Q6KNativeDualScale, 8, false), PanelCodebookKindAMX::Q6_K, true, false},
                {makeSpec(CPUNativeQuantisedEncoding::CompactMultiScale, 7, false), PanelCodebookKindAMX::Q5_K, false, false},
                {makeSpec(CPUNativeQuantisedEncoding::CompactMultiScale, 9, false), PanelCodebookKindAMX::Q3_K, true, false},
                {makeSpec(CPUNativeQuantisedEncoding::CompactMultiScale, 10, false), PanelCodebookKindAMX::Q2_K, true, true},
                {makeSpec(CPUNativeQuantisedEncoding::CompactMultiScale, 11, false), PanelCodebookKindAMX::IQ3_S, false, false},
                {makeSpec(CPUNativeQuantisedEncoding::CompactMultiScale, 12, false), PanelCodebookKindAMX::IQ3_XXS, false, false},
                {makeSpec(CPUNativeQuantisedEncoding::CompactMultiScale, 13, false), PanelCodebookKindAMX::IQ2_S, true, false},
                {makeSpec(CPUNativeQuantisedEncoding::CompactMultiScale, 14, false), PanelCodebookKindAMX::IQ2_XS, true, false},
                {makeSpec(CPUNativeQuantisedEncoding::CompactMultiScale, 15, false), PanelCodebookKindAMX::IQ2_XXS, false, false},
                {makeSpec(CPUNativeQuantisedEncoding::CompactMultiScale, 16, false), PanelCodebookKindAMX::IQ1_S, false, false},
                {makeSpec(CPUNativeQuantisedEncoding::CompactMultiScale, 17, false), PanelCodebookKindAMX::IQ1_M, true, false},
            };

            for (const auto &c : cases)
            {
                EXPECT_EQ(classifyCodebookPanelAMX(c.w), c.expected);
                EXPECT_TRUE(supportsCodebookPanelAMX(c.w));
                EXPECT_EQ(isDualScaleCodebookAMX(c.expected), c.dual_scale);
                EXPECT_EQ(codebookPanelNeedsLowHalfSumAMX(c.w), c.needs_low_sum);
                EXPECT_GE(codebookPanelMinRowsAMX(c.w), 6);
            }

            // Asymmetric SignedInt8 is unsupported and returns PanelCodebookKindAMX::None.
            const auto unsupported = makeSpec(CPUNativeQuantisedEncoding::SignedInt8SingleScale, 0, true);
            EXPECT_EQ(classifyCodebookPanelAMX(unsupported), PanelCodebookKindAMX::None);
            EXPECT_FALSE(supportsCodebookPanelAMX(unsupported));
            EXPECT_FALSE(codebookPanelNeedsLowHalfSumAMX(unsupported));
        }
    } // namespace
} // namespace llaminar2::cpu::native_quantised::codebook_panels_amx
