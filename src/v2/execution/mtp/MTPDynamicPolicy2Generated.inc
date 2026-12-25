/**
 * @file MTPDynamicPolicy2Generated.inc
 * @brief Auto-generated Dynamic MTP 2.0 (Regime B, Tracks 105-107) policy table.
 *        Emitted by scripts/train_mtp_depth_policy.py --mode factorized-v2.
 */
#pragma once

namespace llaminar2::mtp2
{
    inline constexpr uint32_t kMTPDynamicPolicy2SchemaVersion = 2u;

    LLAMINAR_MTP2_HD constexpr int selectGeneratedMTPDynamicPolicy2Index(
        MTPDepthPolicyBackend backend,
        MTPDepthPolicyModelClass model_class,
        MTPVerifyMode verify_mode,
        MTPVerifierPhysicalWidthPolicy width_policy,
        int tp_width,
        int pp_stages,
        int hidden_dim = 0) noexcept
    {
        (void)model_class; (void)pp_stages;
        // Qwen4-35B-A3B (H=2048) ROCm MI50 measured exact-row hardware cost ledgers (monotonic T(d), no QFN d=7 cliff).
        if (hidden_dim == 2048 && backend == MTPDepthPolicyBackend::ROCm &&
            width_policy == MTPVerifierPhysicalWidthPolicy::ExactLogicalRows)
        {
            if (tp_width == 4)
                return (verify_mode == MTPVerifyMode::Greedy) ? 10 : 11;
            return (verify_mode == MTPVerifyMode::Greedy) ? 12 : 13;
        }
        // Qwen4-35B-A3B (H=2048) CPU measured exact-row hardware cost ledger & Qwen4 PAV
        // (emitted via scripts/train_mtp_depth_policy.py --mode factorized-v2 across Q4/Q6/Q8).
        if (hidden_dim == 2048 && backend == MTPDepthPolicyBackend::CPU)
            return (verify_mode == MTPVerifyMode::Greedy) ? 14 : 15;
        if (backend == MTPDepthPolicyBackend::ROCm && verify_mode == MTPVerifyMode::Greedy && width_policy == MTPVerifierPhysicalWidthPolicy::ExactLogicalRows && tp_width == 4) return 0;
        if (backend == MTPDepthPolicyBackend::ROCm && verify_mode == MTPVerifyMode::SpeculativeSampling && width_policy == MTPVerifierPhysicalWidthPolicy::ExactLogicalRows && tp_width == 4) return 1;
        if (backend == MTPDepthPolicyBackend::CUDA && verify_mode == MTPVerifyMode::Greedy && width_policy == MTPVerifierPhysicalWidthPolicy::ExactLogicalRows) return 2;
        if (backend == MTPDepthPolicyBackend::CUDA && verify_mode == MTPVerifyMode::SpeculativeSampling && width_policy == MTPVerifierPhysicalWidthPolicy::ExactLogicalRows) return 3;
        if (backend == MTPDepthPolicyBackend::CUDA && verify_mode == MTPVerifyMode::Greedy) return 4;
        if (backend == MTPDepthPolicyBackend::CUDA && verify_mode == MTPVerifyMode::SpeculativeSampling) return 5;
        if (backend == MTPDepthPolicyBackend::ROCm && verify_mode == MTPVerifyMode::Greedy) return 6;
        if (backend == MTPDepthPolicyBackend::ROCm && verify_mode == MTPVerifyMode::SpeculativeSampling) return 7;
        if (verify_mode == MTPVerifyMode::Greedy) return 8;
        if (verify_mode == MTPVerifyMode::SpeculativeSampling) return 9;
        return -1;
    }

    LLAMINAR_MTP2_HD constexpr float lookupGeneratedMTP2PAV(int entry_idx, float confidence_q) noexcept
    {
        if (entry_idx < 0) return confidence_q;
        const float q = confidence_q < 0.0f ? 0.0f : (confidence_q > 1.0f ? 1.0f : confidence_q);
        switch (entry_idx)
        {
        case 0:
        case 2:
        case 4:
        case 6:
        case 8:
        case 10:
        case 12:
        {
            uint32_t bin = static_cast<uint32_t>(q * 16.0f);
            if (bin >= 16u) bin = 15u;
            switch (bin) { case 0u: return 0.079327f; case 1u: return 0.339583f; case 2u: return 0.346354f; case 3u: return 0.425858f; case 4u: return 0.425858f; case 5u: return 0.425858f; case 6u: return 0.425858f; case 7u: return 0.425858f; case 8u: return 0.537500f; case 9u: return 0.537500f; case 10u: return 0.680000f; case 11u: return 0.680000f; case 12u: return 0.680000f; case 13u: return 0.680000f; case 14u: return 0.747396f; default: return 0.937765f; }
        }
        case 1:
        case 3:
        case 5:
        case 7:
        case 9:
        case 11:
        case 13:
        case 15:
        {
            uint32_t bin = static_cast<uint32_t>(q * 16.0f);
            if (bin >= 16u) bin = 15u;
            switch (bin) { case 0u: return 0.353261f; case 1u: return 0.353261f; case 2u: return 0.432432f; case 3u: return 0.432432f; case 4u: return 0.432432f; case 5u: return 0.432432f; case 6u: return 0.495649f; case 7u: return 0.495649f; case 8u: return 0.495649f; case 9u: return 0.495649f; case 10u: return 0.495649f; case 11u: return 0.495649f; case 12u: return 0.495649f; case 13u: return 0.602431f; case 14u: return 0.768750f; default: return 0.932736f; }
        }
        case 14:
        {
            uint32_t bin = static_cast<uint32_t>(q * 16.0f);
            if (bin >= 16u) bin = 15u;
            switch (bin) { case 0u: return 0.178125f; case 1u: return 0.178125f; case 2u: return 0.303309f; case 3u: return 0.378049f; case 4u: return 0.378049f; case 5u: return 0.404605f; case 6u: return 0.404605f; case 7u: return 0.404605f; case 8u: return 0.404605f; case 9u: return 0.467949f; case 10u: return 0.467949f; case 11u: return 0.489130f; case 12u: return 0.489130f; case 13u: return 0.655063f; case 14u: return 0.655063f; default: return 0.977047f; }
        }
        default: return confidence_q;
        }
    }

    LLAMINAR_MTP2_HD constexpr float lookupGeneratedMTP2Cut(int entry_idx, uint32_t issued_drafts) noexcept
    {
        switch (entry_idx)
        {
        case 0:
        case 6:
            switch (issued_drafts) { case 0u: return 0.000000f; case 1u: return 780.104710f; case 2u: return 273.967273f; case 3u: return 0.000000f; case 4u: return 0.000000f; case 5u: return 0.000000f; case 6u: return 0.000000f; case 7u: return 4531.824006f; case 8u: return 687.881467f; case 9u: return 689.802558f; case 10u: return 686.522905f; case 11u: return 745.385730f; case 12u: return 723.874680f; case 13u: return 727.443457f; case 14u: return 727.428284f; default: return 1e30f; }
        case 1:
        case 7:
            switch (issued_drafts) { case 0u: return 0.000000f; case 1u: return 671.778195f; case 2u: return 236.065407f; case 3u: return 0.000000f; case 4u: return 0.000000f; case 5u: return 0.000000f; case 6u: return 0.000000f; case 7u: return 4166.004617f; case 8u: return 685.339402f; case 9u: return 674.847871f; case 10u: return 649.746968f; case 11u: return 659.805981f; case 12u: return 635.683173f; case 13u: return 671.322513f; case 14u: return 671.308510f; default: return 1e30f; }
        case 2:
            switch (issued_drafts) { case 0u: return 0.000000f; case 1u: return 1625.683325f; case 2u: return 1568.944168f; case 3u: return 1554.182825f; case 4u: return 1645.904870f; case 5u: return 1628.124897f; case 6u: return 1608.487491f; case 7u: return 1482.766321f; case 8u: return 1648.451627f; case 9u: return 1653.020882f; case 10u: return 1645.195944f; case 11u: return 1786.255887f; case 12u: return 1734.706416f; case 13u: return 1743.222336f; case 14u: return 1743.222336f; default: return 1e30f; }
        case 3:
            switch (issued_drafts) { case 0u: return 0.000000f; case 1u: return 1543.431042f; case 2u: return 1496.362848f; case 3u: return 1446.779127f; case 4u: return 1470.689766f; case 5u: return 1571.773200f; case 6u: return 1575.887296f; case 7u: return 1413.218475f; case 8u: return 1642.359775f; case 9u: return 1617.183947f; case 10u: return 1557.065422f; case 11u: return 1581.171023f; case 12u: return 1523.362689f; case 13u: return 1608.735891f; case 14u: return 1608.735891f; default: return 1e30f; }
        case 4:
            switch (issued_drafts) { case 0u: return 0.000000f; case 1u: return 1109.119159f; case 2u: return 1070.408983f; case 3u: return 1538.457535f; case 4u: return 1122.915266f; case 5u: return 1110.784916f; case 6u: return 1105.817262f; case 7u: return 1624.761541f; case 8u: return 1124.652787f; case 9u: return 1127.770151f; case 10u: return 1122.431603f; case 11u: return 1218.669464f; case 12u: return 1183.499942f; case 13u: return 1189.309911f; case 14u: return 1189.309911f; default: return 1e30f; }
        case 5:
            switch (issued_drafts) { case 0u: return 0.000000f; case 1u: return 1053.002705f; case 2u: return 1020.890525f; case 3u: return 1399.921434f; case 4u: return 1003.375117f; case 5u: return 1072.339085f; case 6u: return 1094.311333f; case 7u: return 1548.112947f; case 8u: return 1120.496633f; case 9u: return 1103.320475f; case 10u: return 1062.304733f; case 11u: return 1078.750730f; case 12u: return 1039.311111f; case 13u: return 1097.556806f; case 14u: return 1097.556806f; default: return 1e30f; }
        case 8:
            switch (issued_drafts) { case 0u: return 0.000000f; case 1u: return 18961.824434f; case 2u: return 18300.023991f; case 3u: return 19437.776114f; case 4u: return 19197.686711f; case 5u: return 18990.302709f; case 6u: return 18905.374242f; case 7u: return 19291.107131f; case 8u: return 19227.391863f; case 9u: return 19280.687243f; case 10u: return 19189.417863f; case 11u: return 20834.728386f; case 12u: return 20233.460000f; case 13u: return 20332.788906f; case 14u: return 20332.788906f; default: return 1e30f; }
        case 9:
            switch (issued_drafts) { case 0u: return 0.000000f; case 1u: return 18002.441177f; case 2u: return 17453.441987f; case 3u: return 18094.504913f; case 4u: return 17153.993470f; case 5u: return 18333.021574f; case 6u: return 18708.665536f; case 7u: return 18386.274775f; case 8u: return 19156.337048f; case 9u: return 18862.688448f; case 10u: return 18161.471363f; case 11u: return 18442.636928f; case 12u: return 17768.365710f; case 13u: return 18764.151080f; case 14u: return 18764.151080f; default: return 1e30f; }
        case 10:
        case 11:
            switch (issued_drafts) { case 0u: return 0.000000f; case 1u: return 230.0f; case 2u: return 710.0f; case 3u: return 740.0f; case 4u: return 700.0f; case 5u: return 680.0f; case 6u: return 40.0f; case 7u: return 2120.0f; case 8u: return 660.0f; case 9u: return 660.0f; case 10u: return 660.0f; case 11u: return 640.0f; case 12u: return 670.0f; case 13u: return 660.0f; case 14u: return 670.0f; default: return 1e30f; }
        case 12:
        case 13:
            switch (issued_drafts) { case 0u: return 0.000000f; case 1u: return 0.000000f; case 2u: return 1600.0f; case 3u: return 1800.0f; case 4u: return 1700.0f; case 5u: return 1600.0f; case 6u: return 1000.0f; case 7u: return 5600.0f; case 8u: return 1350.0f; case 9u: return 1350.0f; case 10u: return 1350.0f; case 11u: return 1350.0f; case 12u: return 1350.0f; case 13u: return 1350.0f; case 14u: return 1350.0f; default: return 1e30f; }
        case 14:
            switch (issued_drafts) { case 0u: return 0.000000f; case 1u: return 10511.107405f; case 2u: return 10585.020415f; case 3u: return 10075.892587f; case 4u: return 8839.947017f; case 5u: return 7739.155339f; case 6u: return 7433.159535f; case 7u: return 7727.937694f; case 8u: return 7594.552231f; case 9u: return 7892.366895f; case 10u: return 8043.665971f; case 11u: return 7801.554529f; case 12u: return 7228.089465f; case 13u: return 7618.381939f; case 14u: return 7390.628172f; default: return 1e30f; }
        case 15:
            switch (issued_drafts) { case 0u: return 0.000000f; case 1u: return 10360.367137f; case 2u: return 10564.819084f; case 3u: return 10163.641444f; case 4u: return 8852.563326f; case 5u: return 7558.019653f; case 6u: return 7303.200423f; case 7u: return 7410.346873f; case 8u: return 7303.917304f; case 9u: return 7508.726883f; case 10u: return 7577.382166f; case 11u: return 7522.221697f; case 12u: return 6900.289148f; case 13u: return 7101.616878f; case 14u: return 6945.127641f; default: return 1e30f; }
        default: return 0.0f;
        }
    }

    LLAMINAR_MTP2_HD float lookupGeneratedMTP2TransactionCostUs(int entry_idx, uint32_t depth) noexcept
    {
        if (depth > kMaxDraftDepth) return 0.0f;
        const float fd = static_cast<float>(depth);
        switch (entry_idx)
        {
        case 0: switch (depth) { case 0u: return 6760.320000f; case 1u: return 14282.230000f; case 2u: return 15399.320000f; case 3u: return 16373.220000f; case 4u: return 17337.080000f; case 5u: return 18267.240000f; case 6u: return 19430.720000f; case 7u: return 15951.150000f; case 8u: return 23116.680000f; case 9u: return 23596.080000f; case 10u: return 24075.490000f; case 11u: return 24554.890000f; case 12u: return 25034.290000f; case 13u: return 25513.690000f; case 14u: return 25993.100000f; default: return 26472.500000f; }
        case 1: switch (depth) { case 0u: return 6760.320000f; case 1u: return 14282.230000f; case 2u: return 15399.320000f; case 3u: return 16373.220000f; case 4u: return 17337.080000f; case 5u: return 18267.240000f; case 6u: return 19430.720000f; case 7u: return 15951.150000f; case 8u: return 23116.680000f; case 9u: return 23596.080000f; case 10u: return 24075.490000f; case 11u: return 24554.890000f; case 12u: return 25034.290000f; case 13u: return 25513.690000f; case 14u: return 25993.100000f; default: return 26472.500000f; }
        case 2: return mtp2AddRn((depth == 0u ? 11337.870000f : (depth <= 3u ? 13612.381429f : (depth <= 7u ? 13534.960000f : 13416.077143f))), mtp2MulRn(fd, 1148.842857f));
        case 3: return mtp2AddRn((depth == 0u ? 11337.870000f : (depth <= 3u ? 13612.381429f : (depth <= 7u ? 13534.960000f : 13416.077143f))), mtp2MulRn(fd, 1148.842857f));
        case 4: return mtp2AddRn((depth == 0u ? 6975.810000f : (depth <= 3u ? 9091.782857f : (depth <= 7u ? 9521.620000f : 10045.964286f))), mtp2MulRn(fd, 783.795714f));
        case 5: return mtp2AddRn((depth == 0u ? 6975.810000f : (depth <= 3u ? 9091.782857f : (depth <= 7u ? 9521.620000f : 10045.964286f))), mtp2MulRn(fd, 783.795714f));
        case 6: switch (depth) { case 0u: return 6760.320000f; case 1u: return 14282.230000f; case 2u: return 15399.320000f; case 3u: return 16373.220000f; case 4u: return 17337.080000f; case 5u: return 18267.240000f; case 6u: return 19430.720000f; case 7u: return 15951.150000f; case 8u: return 23116.680000f; case 9u: return 23596.080000f; case 10u: return 24075.490000f; case 11u: return 24554.890000f; case 12u: return 25034.290000f; case 13u: return 25513.690000f; case 14u: return 25993.100000f; default: return 26472.500000f; }
        case 7: switch (depth) { case 0u: return 6760.320000f; case 1u: return 14282.230000f; case 2u: return 15399.320000f; case 3u: return 16373.220000f; case 4u: return 17337.080000f; case 5u: return 18267.240000f; case 6u: return 19430.720000f; case 7u: return 15951.150000f; case 8u: return 23116.680000f; case 9u: return 23596.080000f; case 10u: return 24075.490000f; case 11u: return 24554.890000f; case 12u: return 25034.290000f; case 13u: return 25513.690000f; case 14u: return 25993.100000f; default: return 26472.500000f; }
        case 8: return mtp2AddRn((depth == 0u ? 37200.000000f : (depth <= 3u ? 81000.000000f : (depth <= 7u ? 81000.000000f : 81000.000000f))), mtp2MulRn(fd, 13400.000000f));
        case 9: return mtp2AddRn((depth == 0u ? 37200.000000f : (depth <= 3u ? 81000.000000f : (depth <= 7u ? 81000.000000f : 81000.000000f))), mtp2MulRn(fd, 13400.000000f));
        case 10:
        case 11:
            switch (depth) { case 0u: return 5200.0f; case 1u: return 10360.0f; case 2u: return 10590.0f; case 3u: return 11300.0f; case 4u: return 12040.0f; case 5u: return 12740.0f; case 6u: return 13420.0f; case 7u: return 13460.0f; case 8u: return 15580.0f; case 9u: return 16240.0f; case 10u: return 16900.0f; case 11u: return 17560.0f; case 12u: return 18200.0f; case 13u: return 18870.0f; case 14u: return 19530.0f; default: return 20200.0f; }
        case 12:
        case 13:
            switch (depth) { case 0u: return 8150.0f; case 1u: return 15400.0f; case 2u: return 15900.0f; case 3u: return 17500.0f; case 4u: return 19300.0f; case 5u: return 21000.0f; case 6u: return 22600.0f; case 7u: return 23600.0f; case 8u: return 29200.0f; case 9u: return 30550.0f; case 10u: return 31900.0f; case 11u: return 33250.0f; case 12u: return 34600.0f; case 13u: return 35950.0f; case 14u: return 37300.0f; default: return 38650.0f; }
        case 14:
        case 15:
            switch (depth) { case 0u: return 23952.290000f; case 1u: return 39678.180000f; case 2u: return 47190.030000f; case 3u: return 54701.880000f; case 4u: return 62213.730000f; case 5u: return 68714.000000f; case 6u: return 73827.880000f; case 7u: return 78941.760000f; case 8u: return 83797.180000f; case 9u: return 88652.600000f; case 10u: return 93508.020000f; case 11u: return 98363.440000f; case 12u: return 103218.860000f; case 13u: return 107628.200000f; case 14u: return 112037.540000f; default: return 116446.870000f; }
        default: return 0.0f;
        }
    }

    LLAMINAR_MTP2_HD constexpr float lookupGeneratedMTP2InitialLambda(int entry_idx) noexcept
    {
        switch (entry_idx)
        {
        case 0: return 0.000215040f;
        case 1: return 0.000229574f;
        case 2: return 0.000173114f;
        case 3: return 0.000180949f;
        case 4: return 0.000251774f;
        case 5: return 0.000262061f;
        case 6: return 0.000215040f;
        case 7: return 0.000229574f;
        case 8: return 0.000026882f;
        case 9: return 0.000026882f;
        case 10: return 0.000280000f;
        case 11: return 0.000290000f;
        case 12: return 0.000135000f;
        case 13: return 0.000140000f;
        case 14: return 0.000050622f;
        case 15: return 0.000050108f;
        default: return 0.000250f;
        }
    }

    LLAMINAR_MTP2_HD constexpr float lookupGeneratedMTP2EmaEta(int entry_idx) noexcept
    {
        switch (entry_idx)
        {
        case 0: return 0.062500f;
        case 1: return 0.062500f;
        case 2: return 0.062500f;
        case 3: return 0.062500f;
        case 4: return 0.062500f;
        case 5: return 0.062500f;
        case 6: return 0.062500f;
        case 7: return 0.062500f;
        case 8: return 0.062500f;
        case 9: return 0.062500f;
        case 10: return 0.062500f;
        case 11: return 0.062500f;
        case 12: return 0.062500f;
        case 13: return 0.062500f;
        case 14: return 0.062500f;
        case 15: return 0.062500f;
        default: return 0.0625f;
        }
    }

    LLAMINAR_MTP2_HD constexpr float lookupGeneratedMTP2PriorTokens(int entry_idx) noexcept
    {
        switch (entry_idx)
        {
        case 0: return 4.000000f;
        case 1: return 4.000000f;
        case 2: return 4.000000f;
        case 3: return 4.000000f;
        case 4: return 4.000000f;
        case 5: return 4.000000f;
        case 6: return 4.000000f;
        case 7: return 4.000000f;
        case 8: return 4.000000f;
        case 9: return 4.000000f;
        case 10: return 3.000000f;
        case 11: return 3.000000f;
        case 12: return 3.000000f;
        case 13: return 3.000000f;
        case 14: return 4.000000f;
        case 15: return 4.000000f;
        default: return 4.0f;
        }
    }

    LLAMINAR_MTP2_HD constexpr int lookupGeneratedMTP2InitialDepth(int entry_idx) noexcept
    {
        switch (entry_idx)
        {
        case 0: return 7;
        case 1: return 7;
        case 2: return 5;
        case 3: return 5;
        case 4: return 3;
        case 5: return 5;
        case 6: return 7;
        case 7: return 7;
        case 8: return 2;
        case 9: return 2;
        case 10: return 4;
        case 11: return 4;
        case 12: return 3;
        case 13: return 3;
        case 14: return 2;
        case 15: return 3;
        default: return 7;
        }
    }

    LLAMINAR_MTP2_HD constexpr MTPDynamicPolicy2Entry
    resolveGeneratedMTPDynamicPolicy2Entry(
        MTPDepthPolicyBackend backend,
        MTPDepthPolicyModelClass model_class,
        MTPVerifyMode verify_mode,
        const MTPDepthPolicyScope &scope) noexcept
    {
        const int idx = selectGeneratedMTPDynamicPolicy2Index(
            backend, model_class, verify_mode,
            scope.verifier_width_policy, scope.tp_width, scope.pp_stages, scope.hidden_dim);
        switch (idx)
        {
        case 0:
            return {
                .schema_version = kMTPDynamicPolicy2SchemaVersion,
                .valid = true,
                .ledger = {
                    .draft_hop_us = 479.402857f,
                    .verifier_m1_us = 6760.320000f,
                    .verifier_m4_us = 14935.011429f,
                    .verifier_m8_us = 12595.330000f,
                    .verifier_m16_us = 19281.457143f,
                    .has_exact_rows = true,
                    .r0 = 6760.320000f, .r1 = 14282.230000f, .r2 = 15399.320000f, .r3 = 16373.220000f, .r4 = 17337.080000f, .r5 = 18267.240000f, .r6 = 19430.720000f, .r7 = 15951.150000f, .r8 = 23116.680000f, .r9 = 23596.080000f, .r10 = 24075.490000f, .r11 = 24554.890000f, .r12 = 25034.290000f, .r13 = 25513.690000f, .r14 = 25993.100000f, .r15 = 26472.500000f,
                },
                .pav = { .bin_count = 16u, .p0 = 0.079327f, .p1 = 0.339583f, .p2 = 0.346354f, .p3 = 0.425858f, .p4 = 0.425858f, .p5 = 0.425858f, .p6 = 0.425858f, .p7 = 0.425858f, .p8 = 0.537500f, .p9 = 0.537500f, .p10 = 0.680000f, .p11 = 0.680000f, .p12 = 0.680000f, .p13 = 0.680000f, .p14 = 0.747396f, .p15 = 0.937765f },
                .cuts = { .c0 = 0.000000f, .c1 = 780.104710f, .c2 = 273.967273f, .c3 = 0.000000f, .c4 = 0.000000f, .c5 = 0.000000f, .c6 = 0.000000f, .c7 = 4531.824006f, .c8 = 687.881467f, .c9 = 689.802558f, .c10 = 686.522905f, .c11 = 745.385730f, .c12 = 723.874680f, .c13 = 727.443457f, .c14 = 727.428284f },
                .initial_lambda_tok_per_us = 0.000215040f,
                .ema_eta = 0.062500f,
                .prior_tokens = 4.000000f,
                .initial_depth = 7,
            };
        case 1:
            return {
                .schema_version = kMTPDynamicPolicy2SchemaVersion,
                .valid = true,
                .ledger = {
                    .draft_hop_us = 479.402857f,
                    .verifier_m1_us = 6760.320000f,
                    .verifier_m4_us = 14935.011429f,
                    .verifier_m8_us = 12595.330000f,
                    .verifier_m16_us = 19281.457143f,
                    .has_exact_rows = true,
                    .r0 = 6760.320000f, .r1 = 14282.230000f, .r2 = 15399.320000f, .r3 = 16373.220000f, .r4 = 17337.080000f, .r5 = 18267.240000f, .r6 = 19430.720000f, .r7 = 15951.150000f, .r8 = 23116.680000f, .r9 = 23596.080000f, .r10 = 24075.490000f, .r11 = 24554.890000f, .r12 = 25034.290000f, .r13 = 25513.690000f, .r14 = 25993.100000f, .r15 = 26472.500000f,
                },
                .pav = { .bin_count = 16u, .p0 = 0.353261f, .p1 = 0.353261f, .p2 = 0.432432f, .p3 = 0.432432f, .p4 = 0.432432f, .p5 = 0.432432f, .p6 = 0.495649f, .p7 = 0.495649f, .p8 = 0.495649f, .p9 = 0.495649f, .p10 = 0.495649f, .p11 = 0.495649f, .p12 = 0.495649f, .p13 = 0.602431f, .p14 = 0.768750f, .p15 = 0.932736f },
                .cuts = { .c0 = 0.000000f, .c1 = 671.778195f, .c2 = 236.065407f, .c3 = 0.000000f, .c4 = 0.000000f, .c5 = 0.000000f, .c6 = 0.000000f, .c7 = 4166.004617f, .c8 = 685.339402f, .c9 = 674.847871f, .c10 = 649.746968f, .c11 = 659.805981f, .c12 = 635.683173f, .c13 = 671.322513f, .c14 = 671.308510f },
                .initial_lambda_tok_per_us = 0.000229574f,
                .ema_eta = 0.062500f,
                .prior_tokens = 4.000000f,
                .initial_depth = 7,
            };
        case 2:
            return {
                .schema_version = kMTPDynamicPolicy2SchemaVersion,
                .valid = true,
                .ledger = {
                    .draft_hop_us = 1148.842857f,
                    .verifier_m1_us = 11337.870000f,
                    .verifier_m4_us = 13612.381429f,
                    .verifier_m8_us = 13534.960000f,
                    .verifier_m16_us = 13416.077143f,
                    .has_exact_rows = false,
                },
                .pav = { .bin_count = 16u, .p0 = 0.079327f, .p1 = 0.339583f, .p2 = 0.346354f, .p3 = 0.425858f, .p4 = 0.425858f, .p5 = 0.425858f, .p6 = 0.425858f, .p7 = 0.425858f, .p8 = 0.537500f, .p9 = 0.537500f, .p10 = 0.680000f, .p11 = 0.680000f, .p12 = 0.680000f, .p13 = 0.680000f, .p14 = 0.747396f, .p15 = 0.937765f },
                .cuts = { .c0 = 0.000000f, .c1 = 1625.683325f, .c2 = 1568.944168f, .c3 = 1554.182825f, .c4 = 1645.904870f, .c5 = 1628.124897f, .c6 = 1608.487491f, .c7 = 1482.766321f, .c8 = 1648.451627f, .c9 = 1653.020882f, .c10 = 1645.195944f, .c11 = 1786.255887f, .c12 = 1734.706416f, .c13 = 1743.222336f, .c14 = 1743.222336f },
                .initial_lambda_tok_per_us = 0.000173114f,
                .ema_eta = 0.062500f,
                .prior_tokens = 4.000000f,
                .initial_depth = 5,
            };
        case 3:
            return {
                .schema_version = kMTPDynamicPolicy2SchemaVersion,
                .valid = true,
                .ledger = {
                    .draft_hop_us = 1148.842857f,
                    .verifier_m1_us = 11337.870000f,
                    .verifier_m4_us = 13612.381429f,
                    .verifier_m8_us = 13534.960000f,
                    .verifier_m16_us = 13416.077143f,
                    .has_exact_rows = false,
                },
                .pav = { .bin_count = 16u, .p0 = 0.353261f, .p1 = 0.353261f, .p2 = 0.432432f, .p3 = 0.432432f, .p4 = 0.432432f, .p5 = 0.432432f, .p6 = 0.495649f, .p7 = 0.495649f, .p8 = 0.495649f, .p9 = 0.495649f, .p10 = 0.495649f, .p11 = 0.495649f, .p12 = 0.495649f, .p13 = 0.602431f, .p14 = 0.768750f, .p15 = 0.932736f },
                .cuts = { .c0 = 0.000000f, .c1 = 1543.431042f, .c2 = 1496.362848f, .c3 = 1446.779127f, .c4 = 1470.689766f, .c5 = 1571.773200f, .c6 = 1575.887296f, .c7 = 1413.218475f, .c8 = 1642.359775f, .c9 = 1617.183947f, .c10 = 1557.065422f, .c11 = 1581.171023f, .c12 = 1523.362689f, .c13 = 1608.735891f, .c14 = 1608.735891f },
                .initial_lambda_tok_per_us = 0.000180949f,
                .ema_eta = 0.062500f,
                .prior_tokens = 4.000000f,
                .initial_depth = 5,
            };
        case 4:
            return {
                .schema_version = kMTPDynamicPolicy2SchemaVersion,
                .valid = true,
                .ledger = {
                    .draft_hop_us = 783.795714f,
                    .verifier_m1_us = 6975.810000f,
                    .verifier_m4_us = 9091.782857f,
                    .verifier_m8_us = 9521.620000f,
                    .verifier_m16_us = 10045.964286f,
                    .has_exact_rows = false,
                },
                .pav = { .bin_count = 16u, .p0 = 0.079327f, .p1 = 0.339583f, .p2 = 0.346354f, .p3 = 0.425858f, .p4 = 0.425858f, .p5 = 0.425858f, .p6 = 0.425858f, .p7 = 0.425858f, .p8 = 0.537500f, .p9 = 0.537500f, .p10 = 0.680000f, .p11 = 0.680000f, .p12 = 0.680000f, .p13 = 0.680000f, .p14 = 0.747396f, .p15 = 0.937765f },
                .cuts = { .c0 = 0.000000f, .c1 = 1109.119159f, .c2 = 1070.408983f, .c3 = 1538.457535f, .c4 = 1122.915266f, .c5 = 1110.784916f, .c6 = 1105.817262f, .c7 = 1624.761541f, .c8 = 1124.652787f, .c9 = 1127.770151f, .c10 = 1122.431603f, .c11 = 1218.669464f, .c12 = 1183.499942f, .c13 = 1189.309911f, .c14 = 1189.309911f },
                .initial_lambda_tok_per_us = 0.000251774f,
                .ema_eta = 0.062500f,
                .prior_tokens = 4.000000f,
                .initial_depth = 3,
            };
        case 5:
            return {
                .schema_version = kMTPDynamicPolicy2SchemaVersion,
                .valid = true,
                .ledger = {
                    .draft_hop_us = 783.795714f,
                    .verifier_m1_us = 6975.810000f,
                    .verifier_m4_us = 9091.782857f,
                    .verifier_m8_us = 9521.620000f,
                    .verifier_m16_us = 10045.964286f,
                    .has_exact_rows = false,
                },
                .pav = { .bin_count = 16u, .p0 = 0.353261f, .p1 = 0.353261f, .p2 = 0.432432f, .p3 = 0.432432f, .p4 = 0.432432f, .p5 = 0.432432f, .p6 = 0.495649f, .p7 = 0.495649f, .p8 = 0.495649f, .p9 = 0.495649f, .p10 = 0.495649f, .p11 = 0.495649f, .p12 = 0.495649f, .p13 = 0.602431f, .p14 = 0.768750f, .p15 = 0.932736f },
                .cuts = { .c0 = 0.000000f, .c1 = 1053.002705f, .c2 = 1020.890525f, .c3 = 1399.921434f, .c4 = 1003.375117f, .c5 = 1072.339085f, .c6 = 1094.311333f, .c7 = 1548.112947f, .c8 = 1120.496633f, .c9 = 1103.320475f, .c10 = 1062.304733f, .c11 = 1078.750730f, .c12 = 1039.311111f, .c13 = 1097.556806f, .c14 = 1097.556806f },
                .initial_lambda_tok_per_us = 0.000262061f,
                .ema_eta = 0.062500f,
                .prior_tokens = 4.000000f,
                .initial_depth = 5,
            };
        case 6:
            return {
                .schema_version = kMTPDynamicPolicy2SchemaVersion,
                .valid = true,
                .ledger = {
                    .draft_hop_us = 479.402857f,
                    .verifier_m1_us = 6760.320000f,
                    .verifier_m4_us = 14935.011429f,
                    .verifier_m8_us = 12595.330000f,
                    .verifier_m16_us = 19281.457143f,
                    .has_exact_rows = true,
                    .r0 = 6760.320000f, .r1 = 14282.230000f, .r2 = 15399.320000f, .r3 = 16373.220000f, .r4 = 17337.080000f, .r5 = 18267.240000f, .r6 = 19430.720000f, .r7 = 15951.150000f, .r8 = 23116.680000f, .r9 = 23596.080000f, .r10 = 24075.490000f, .r11 = 24554.890000f, .r12 = 25034.290000f, .r13 = 25513.690000f, .r14 = 25993.100000f, .r15 = 26472.500000f,
                },
                .pav = { .bin_count = 16u, .p0 = 0.079327f, .p1 = 0.339583f, .p2 = 0.346354f, .p3 = 0.425858f, .p4 = 0.425858f, .p5 = 0.425858f, .p6 = 0.425858f, .p7 = 0.425858f, .p8 = 0.537500f, .p9 = 0.537500f, .p10 = 0.680000f, .p11 = 0.680000f, .p12 = 0.680000f, .p13 = 0.680000f, .p14 = 0.747396f, .p15 = 0.937765f },
                .cuts = { .c0 = 0.000000f, .c1 = 780.104710f, .c2 = 273.967273f, .c3 = 0.000000f, .c4 = 0.000000f, .c5 = 0.000000f, .c6 = 0.000000f, .c7 = 4531.824006f, .c8 = 687.881467f, .c9 = 689.802558f, .c10 = 686.522905f, .c11 = 745.385730f, .c12 = 723.874680f, .c13 = 727.443457f, .c14 = 727.428284f },
                .initial_lambda_tok_per_us = 0.000215040f,
                .ema_eta = 0.062500f,
                .prior_tokens = 4.000000f,
                .initial_depth = 7,
            };
        case 7:
            return {
                .schema_version = kMTPDynamicPolicy2SchemaVersion,
                .valid = true,
                .ledger = {
                    .draft_hop_us = 479.402857f,
                    .verifier_m1_us = 6760.320000f,
                    .verifier_m4_us = 14935.011429f,
                    .verifier_m8_us = 12595.330000f,
                    .verifier_m16_us = 19281.457143f,
                    .has_exact_rows = true,
                    .r0 = 6760.320000f, .r1 = 14282.230000f, .r2 = 15399.320000f, .r3 = 16373.220000f, .r4 = 17337.080000f, .r5 = 18267.240000f, .r6 = 19430.720000f, .r7 = 15951.150000f, .r8 = 23116.680000f, .r9 = 23596.080000f, .r10 = 24075.490000f, .r11 = 24554.890000f, .r12 = 25034.290000f, .r13 = 25513.690000f, .r14 = 25993.100000f, .r15 = 26472.500000f,
                },
                .pav = { .bin_count = 16u, .p0 = 0.353261f, .p1 = 0.353261f, .p2 = 0.432432f, .p3 = 0.432432f, .p4 = 0.432432f, .p5 = 0.432432f, .p6 = 0.495649f, .p7 = 0.495649f, .p8 = 0.495649f, .p9 = 0.495649f, .p10 = 0.495649f, .p11 = 0.495649f, .p12 = 0.495649f, .p13 = 0.602431f, .p14 = 0.768750f, .p15 = 0.932736f },
                .cuts = { .c0 = 0.000000f, .c1 = 671.778195f, .c2 = 236.065407f, .c3 = 0.000000f, .c4 = 0.000000f, .c5 = 0.000000f, .c6 = 0.000000f, .c7 = 4166.004617f, .c8 = 685.339402f, .c9 = 674.847871f, .c10 = 649.746968f, .c11 = 659.805981f, .c12 = 635.683173f, .c13 = 671.322513f, .c14 = 671.308510f },
                .initial_lambda_tok_per_us = 0.000229574f,
                .ema_eta = 0.062500f,
                .prior_tokens = 4.000000f,
                .initial_depth = 7,
            };
        case 8:
            return {
                .schema_version = kMTPDynamicPolicy2SchemaVersion,
                .valid = true,
                .ledger = {
                    .draft_hop_us = 13400.000000f,
                    .verifier_m1_us = 37200.000000f,
                    .verifier_m4_us = 81000.000000f,
                    .verifier_m8_us = 81000.000000f,
                    .verifier_m16_us = 81000.000000f,
                    .has_exact_rows = false,
                },
                .pav = { .bin_count = 16u, .p0 = 0.079327f, .p1 = 0.339583f, .p2 = 0.346354f, .p3 = 0.425858f, .p4 = 0.425858f, .p5 = 0.425858f, .p6 = 0.425858f, .p7 = 0.425858f, .p8 = 0.537500f, .p9 = 0.537500f, .p10 = 0.680000f, .p11 = 0.680000f, .p12 = 0.680000f, .p13 = 0.680000f, .p14 = 0.747396f, .p15 = 0.937765f },
                .cuts = { .c0 = 0.000000f, .c1 = 18961.824434f, .c2 = 18300.023991f, .c3 = 19437.776114f, .c4 = 19197.686711f, .c5 = 18990.302709f, .c6 = 18905.374242f, .c7 = 19291.107131f, .c8 = 19227.391863f, .c9 = 19280.687243f, .c10 = 19189.417863f, .c11 = 20834.728386f, .c12 = 20233.460000f, .c13 = 20332.788906f, .c14 = 20332.788906f },
                .initial_lambda_tok_per_us = 0.000026882f,
                .ema_eta = 0.062500f,
                .prior_tokens = 4.000000f,
                .initial_depth = 2,
            };
        case 9:
            return {
                .schema_version = kMTPDynamicPolicy2SchemaVersion,
                .valid = true,
                .ledger = {
                    .draft_hop_us = 13400.000000f,
                    .verifier_m1_us = 37200.000000f,
                    .verifier_m4_us = 81000.000000f,
                    .verifier_m8_us = 81000.000000f,
                    .verifier_m16_us = 81000.000000f,
                    .has_exact_rows = false,
                },
                .pav = { .bin_count = 16u, .p0 = 0.353261f, .p1 = 0.353261f, .p2 = 0.432432f, .p3 = 0.432432f, .p4 = 0.432432f, .p5 = 0.432432f, .p6 = 0.495649f, .p7 = 0.495649f, .p8 = 0.495649f, .p9 = 0.495649f, .p10 = 0.495649f, .p11 = 0.495649f, .p12 = 0.495649f, .p13 = 0.602431f, .p14 = 0.768750f, .p15 = 0.932736f },
                .cuts = { .c0 = 0.000000f, .c1 = 18002.441177f, .c2 = 17453.441987f, .c3 = 18094.504913f, .c4 = 17153.993470f, .c5 = 18333.021574f, .c6 = 18708.665536f, .c7 = 18386.274775f, .c8 = 19156.337048f, .c9 = 18862.688448f, .c10 = 18161.471363f, .c11 = 18442.636928f, .c12 = 17768.365710f, .c13 = 18764.151080f, .c14 = 18764.151080f },
                .initial_lambda_tok_per_us = 0.000026882f,
                .ema_eta = 0.062500f,
                .prior_tokens = 4.000000f,
                .initial_depth = 2,
            };
        case 10:
            return {
                .schema_version = kMTPDynamicPolicy2SchemaVersion,
                .valid = true,
                .ledger = {
                    .draft_hop_us = 660.0f,
                    .verifier_m1_us = 5200.0f,
                    .verifier_m4_us = 9320.0f,
                    .verifier_m8_us = 8840.0f,
                    .verifier_m16_us = 10300.0f,
                    .has_exact_rows = true,
                    .r0 = 5200.0f, .r1 = 10360.0f, .r2 = 10590.0f, .r3 = 11300.0f, .r4 = 12040.0f, .r5 = 12740.0f, .r6 = 13420.0f, .r7 = 13460.0f, .r8 = 15580.0f, .r9 = 16240.0f, .r10 = 16900.0f, .r11 = 17560.0f, .r12 = 18200.0f, .r13 = 18870.0f, .r14 = 19530.0f, .r15 = 20200.0f,
                },
                .pav = { .bin_count = 16u, .p0 = 0.079327f, .p1 = 0.339583f, .p2 = 0.346354f, .p3 = 0.425858f, .p4 = 0.425858f, .p5 = 0.425858f, .p6 = 0.425858f, .p7 = 0.425858f, .p8 = 0.537500f, .p9 = 0.537500f, .p10 = 0.680000f, .p11 = 0.680000f, .p12 = 0.680000f, .p13 = 0.680000f, .p14 = 0.747396f, .p15 = 0.937765f },
                .cuts = { .c0 = 0.0f, .c1 = 230.0f, .c2 = 710.0f, .c3 = 740.0f, .c4 = 700.0f, .c5 = 680.0f, .c6 = 40.0f, .c7 = 2120.0f, .c8 = 660.0f, .c9 = 660.0f, .c10 = 660.0f, .c11 = 640.0f, .c12 = 670.0f, .c13 = 660.0f, .c14 = 670.0f },
                .initial_lambda_tok_per_us = 0.000280000f,
                .ema_eta = 0.062500f,
                .prior_tokens = 3.000000f,
                .initial_depth = 4,
            };
        case 11:
            return {
                .schema_version = kMTPDynamicPolicy2SchemaVersion,
                .valid = true,
                .ledger = {
                    .draft_hop_us = 660.0f,
                    .verifier_m1_us = 5200.0f,
                    .verifier_m4_us = 9320.0f,
                    .verifier_m8_us = 8840.0f,
                    .verifier_m16_us = 10300.0f,
                    .has_exact_rows = true,
                    .r0 = 5200.0f, .r1 = 10360.0f, .r2 = 10590.0f, .r3 = 11300.0f, .r4 = 12040.0f, .r5 = 12740.0f, .r6 = 13420.0f, .r7 = 13460.0f, .r8 = 15580.0f, .r9 = 16240.0f, .r10 = 16900.0f, .r11 = 17560.0f, .r12 = 18200.0f, .r13 = 18870.0f, .r14 = 19530.0f, .r15 = 20200.0f,
                },
                .pav = { .bin_count = 16u, .p0 = 0.353261f, .p1 = 0.353261f, .p2 = 0.432432f, .p3 = 0.432432f, .p4 = 0.432432f, .p5 = 0.432432f, .p6 = 0.495649f, .p7 = 0.495649f, .p8 = 0.495649f, .p9 = 0.495649f, .p10 = 0.495649f, .p11 = 0.495649f, .p12 = 0.495649f, .p13 = 0.602431f, .p14 = 0.768750f, .p15 = 0.932736f },
                .cuts = { .c0 = 0.0f, .c1 = 230.0f, .c2 = 710.0f, .c3 = 740.0f, .c4 = 700.0f, .c5 = 680.0f, .c6 = 40.0f, .c7 = 2120.0f, .c8 = 660.0f, .c9 = 660.0f, .c10 = 660.0f, .c11 = 640.0f, .c12 = 670.0f, .c13 = 660.0f, .c14 = 670.0f },
                .initial_lambda_tok_per_us = 0.000290000f,
                .ema_eta = 0.062500f,
                .prior_tokens = 3.000000f,
                .initial_depth = 4,
            };
        case 12:
            return {
                .schema_version = kMTPDynamicPolicy2SchemaVersion,
                .valid = true,
                .ledger = {
                    .draft_hop_us = 1350.0f,
                    .verifier_m1_us = 8150.0f,
                    .verifier_m4_us = 12660.0f,
                    .verifier_m8_us = 11710.0f,
                    .verifier_m16_us = 15770.0f,
                    .has_exact_rows = true,
                    .r0 = 8150.0f, .r1 = 15400.0f, .r2 = 15900.0f, .r3 = 17500.0f, .r4 = 19300.0f, .r5 = 21000.0f, .r6 = 22600.0f, .r7 = 23600.0f, .r8 = 29200.0f, .r9 = 30550.0f, .r10 = 31900.0f, .r11 = 33250.0f, .r12 = 34600.0f, .r13 = 35950.0f, .r14 = 37300.0f, .r15 = 38650.0f,
                },
                .pav = { .bin_count = 16u, .p0 = 0.079327f, .p1 = 0.339583f, .p2 = 0.346354f, .p3 = 0.425858f, .p4 = 0.425858f, .p5 = 0.425858f, .p6 = 0.425858f, .p7 = 0.425858f, .p8 = 0.537500f, .p9 = 0.537500f, .p10 = 0.680000f, .p11 = 0.680000f, .p12 = 0.680000f, .p13 = 0.680000f, .p14 = 0.747396f, .p15 = 0.937765f },
                .cuts = { .c0 = 0.0f, .c1 = 0.0f, .c2 = 1600.0f, .c3 = 1800.0f, .c4 = 1700.0f, .c5 = 1600.0f, .c6 = 1000.0f, .c7 = 5600.0f, .c8 = 1350.0f, .c9 = 1350.0f, .c10 = 1350.0f, .c11 = 1350.0f, .c12 = 1350.0f, .c13 = 1350.0f, .c14 = 1350.0f },
                .initial_lambda_tok_per_us = 0.000135000f,
                .ema_eta = 0.062500f,
                .prior_tokens = 3.000000f,
                .initial_depth = 3,
            };
        case 13:
            return {
                .schema_version = kMTPDynamicPolicy2SchemaVersion,
                .valid = true,
                .ledger = {
                    .draft_hop_us = 1350.0f,
                    .verifier_m1_us = 8150.0f,
                    .verifier_m4_us = 12660.0f,
                    .verifier_m8_us = 11710.0f,
                    .verifier_m16_us = 15770.0f,
                    .has_exact_rows = true,
                    .r0 = 8150.0f, .r1 = 15400.0f, .r2 = 15900.0f, .r3 = 17500.0f, .r4 = 19300.0f, .r5 = 21000.0f, .r6 = 22600.0f, .r7 = 23600.0f, .r8 = 29200.0f, .r9 = 30550.0f, .r10 = 31900.0f, .r11 = 33250.0f, .r12 = 34600.0f, .r13 = 35950.0f, .r14 = 37300.0f, .r15 = 38650.0f,
                },
                .pav = { .bin_count = 16u, .p0 = 0.353261f, .p1 = 0.353261f, .p2 = 0.432432f, .p3 = 0.432432f, .p4 = 0.432432f, .p5 = 0.432432f, .p6 = 0.495649f, .p7 = 0.495649f, .p8 = 0.495649f, .p9 = 0.495649f, .p10 = 0.495649f, .p11 = 0.495649f, .p12 = 0.495649f, .p13 = 0.602431f, .p14 = 0.768750f, .p15 = 0.932736f },
                .cuts = { .c0 = 0.0f, .c1 = 0.0f, .c2 = 1600.0f, .c3 = 1800.0f, .c4 = 1700.0f, .c5 = 1600.0f, .c6 = 1000.0f, .c7 = 5600.0f, .c8 = 1350.0f, .c9 = 1350.0f, .c10 = 1350.0f, .c11 = 1350.0f, .c12 = 1350.0f, .c13 = 1350.0f, .c14 = 1350.0f },
                .initial_lambda_tok_per_us = 0.000140000f,
                .ema_eta = 0.062500f,
                .prior_tokens = 3.000000f,
                .initial_depth = 3,
            };
        case 14:
            return {
                .schema_version = kMTPDynamicPolicy2SchemaVersion,
                .valid = true,
                .ledger = {
                    .draft_hop_us = 1282.000000f,
                    .verifier_m1_us = 23952.290000f,
                    .verifier_m4_us = 50855.880000f,
                    .verifier_m8_us = 69967.760000f,
                    .verifier_m16_us = 97216.870000f,
                    .has_exact_rows = true,
                    .r0 = 23952.290000f, .r1 = 39678.180000f, .r2 = 47190.030000f, .r3 = 54701.880000f, .r4 = 62213.730000f, .r5 = 68714.000000f, .r6 = 73827.880000f, .r7 = 78941.760000f, .r8 = 83797.180000f, .r9 = 88652.600000f, .r10 = 93508.020000f, .r11 = 98363.440000f, .r12 = 103218.860000f, .r13 = 107628.200000f, .r14 = 112037.540000f, .r15 = 116446.870000f,
                },
                .pav = { .bin_count = 16u, .p0 = 0.178125f, .p1 = 0.178125f, .p2 = 0.303309f, .p3 = 0.378049f, .p4 = 0.378049f, .p5 = 0.404605f, .p6 = 0.404605f, .p7 = 0.404605f, .p8 = 0.404605f, .p9 = 0.467949f, .p10 = 0.467949f, .p11 = 0.489130f, .p12 = 0.489130f, .p13 = 0.655063f, .p14 = 0.655063f, .p15 = 0.977047f },
                .cuts = { .c0 = 0.000000f, .c1 = 10511.107405f, .c2 = 10585.020415f, .c3 = 10075.892587f, .c4 = 8839.947017f, .c5 = 7739.155339f, .c6 = 7433.159535f, .c7 = 7727.937694f, .c8 = 7594.552231f, .c9 = 7892.366895f, .c10 = 8043.665971f, .c11 = 7801.554529f, .c12 = 7228.089465f, .c13 = 7618.381939f, .c14 = 7390.628172f },
                .initial_lambda_tok_per_us = 0.000050622f,
                .ema_eta = 0.062500f,
                .prior_tokens = 4.000000f,
                .initial_depth = 2,
            };
        case 15:
            return {
                .schema_version = kMTPDynamicPolicy2SchemaVersion,
                .valid = true,
                .ledger = {
                    .draft_hop_us = 1282.000000f,
                    .verifier_m1_us = 23952.290000f,
                    .verifier_m4_us = 50855.880000f,
                    .verifier_m8_us = 69967.760000f,
                    .verifier_m16_us = 97216.870000f,
                    .has_exact_rows = true,
                    .r0 = 23952.290000f, .r1 = 39678.180000f, .r2 = 47190.030000f, .r3 = 54701.880000f, .r4 = 62213.730000f, .r5 = 68714.000000f, .r6 = 73827.880000f, .r7 = 78941.760000f, .r8 = 83797.180000f, .r9 = 88652.600000f, .r10 = 93508.020000f, .r11 = 98363.440000f, .r12 = 103218.860000f, .r13 = 107628.200000f, .r14 = 112037.540000f, .r15 = 116446.870000f,
                },
                .pav = { .bin_count = 16u, .p0 = 0.353261f, .p1 = 0.353261f, .p2 = 0.432432f, .p3 = 0.432432f, .p4 = 0.432432f, .p5 = 0.432432f, .p6 = 0.495649f, .p7 = 0.495649f, .p8 = 0.495649f, .p9 = 0.495649f, .p10 = 0.495649f, .p11 = 0.495649f, .p12 = 0.495649f, .p13 = 0.602431f, .p14 = 0.768750f, .p15 = 0.932736f },
                .cuts = { .c0 = 0.000000f, .c1 = 10360.367137f, .c2 = 10564.819084f, .c3 = 10163.641444f, .c4 = 8852.563326f, .c5 = 7558.019653f, .c6 = 7303.200423f, .c7 = 7410.346873f, .c8 = 7303.917304f, .c9 = 7508.726883f, .c10 = 7577.382166f, .c11 = 7522.221697f, .c12 = 6900.289148f, .c13 = 7101.616878f, .c14 = 6945.127641f },
                .initial_lambda_tok_per_us = 0.000050108f,
                .ema_eta = 0.062500f,
                .prior_tokens = 4.000000f,
                .initial_depth = 3,
            };
        default: return {};
        }
    }
} // namespace llaminar2::mtp2
