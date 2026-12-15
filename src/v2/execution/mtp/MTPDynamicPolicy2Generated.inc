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
        int pp_stages) noexcept
    {
        (void)model_class; (void)pp_stages;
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
        {
            uint32_t bin = static_cast<uint32_t>(q * 16.0f);
            if (bin >= 16u) bin = 15u;
            switch (bin) { case 0u: return 0.353261f; case 1u: return 0.353261f; case 2u: return 0.432432f; case 3u: return 0.432432f; case 4u: return 0.432432f; case 5u: return 0.432432f; case 6u: return 0.495649f; case 7u: return 0.495649f; case 8u: return 0.495649f; case 9u: return 0.495649f; case 10u: return 0.495649f; case 11u: return 0.495649f; case 12u: return 0.495649f; case 13u: return 0.602431f; case 14u: return 0.768750f; default: return 0.932736f; }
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
            switch (issued_drafts) { case 0u: return 0.000000f; case 1u: return 70045.545482f; case 2u: return 67600.834890f; case 3u: return 71803.725199f; case 4u: return 70916.827775f; case 5u: return 70150.745080f; case 6u: return 69837.016789f; case 7u: return 71261.925596f; case 8u: return 71026.559494f; case 9u: return 71223.434218f; case 10u: return 70886.282404f; case 11u: return 76964.108592f; case 12u: return 74743.005150f; case 13u: return 75109.929169f; case 14u: return 75109.929169f; default: return 1e30f; }
        case 9:
            switch (issued_drafts) { case 0u: return 0.000000f; case 1u: return 66501.555092f; case 2u: return 64473.535699f; case 3u: return 66841.641282f; case 4u: return 63367.363939f; case 5u: return 67722.728950f; case 6u: return 69110.368959f; case 7u: return 67919.447863f; case 8u: return 70764.080886f; case 9u: return 69679.334194f; case 10u: return 67089.017347f; case 11u: return 68127.651340f; case 12u: return 65636.873334f; case 13u: return 69315.334212f; case 14u: return 69315.334212f; default: return 1e30f; }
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
        case 8: return mtp2AddRn((depth == 0u ? 96700.000000f : (depth <= 3u ? 131900.000000f : (depth <= 7u ? 131900.000000f : 131900.000000f))), mtp2MulRn(fd, 49500.000000f));
        case 9: return mtp2AddRn((depth == 0u ? 96700.000000f : (depth <= 3u ? 131900.000000f : (depth <= 7u ? 131900.000000f : 131900.000000f))), mtp2MulRn(fd, 49500.000000f));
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
        case 8: return 0.000010456f;
        case 9: return 0.000010677f;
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
            scope.verifier_width_policy, scope.tp_width, scope.pp_stages);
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
                    .draft_hop_us = 49500.000000f,
                    .verifier_m1_us = 96700.000000f,
                    .verifier_m4_us = 131900.000000f,
                    .verifier_m8_us = 131900.000000f,
                    .verifier_m16_us = 131900.000000f,
                    .has_exact_rows = false,
                },
                .pav = { .bin_count = 16u, .p0 = 0.079327f, .p1 = 0.339583f, .p2 = 0.346354f, .p3 = 0.425858f, .p4 = 0.425858f, .p5 = 0.425858f, .p6 = 0.425858f, .p7 = 0.425858f, .p8 = 0.537500f, .p9 = 0.537500f, .p10 = 0.680000f, .p11 = 0.680000f, .p12 = 0.680000f, .p13 = 0.680000f, .p14 = 0.747396f, .p15 = 0.937765f },
                .cuts = { .c0 = 0.000000f, .c1 = 70045.545482f, .c2 = 67600.834890f, .c3 = 71803.725199f, .c4 = 70916.827775f, .c5 = 70150.745080f, .c6 = 69837.016789f, .c7 = 71261.925596f, .c8 = 71026.559494f, .c9 = 71223.434218f, .c10 = 70886.282404f, .c11 = 76964.108592f, .c12 = 74743.005150f, .c13 = 75109.929169f, .c14 = 75109.929169f },
                .initial_lambda_tok_per_us = 0.000010456f,
                .ema_eta = 0.062500f,
                .prior_tokens = 4.000000f,
                .initial_depth = 2,
            };
        case 9:
            return {
                .schema_version = kMTPDynamicPolicy2SchemaVersion,
                .valid = true,
                .ledger = {
                    .draft_hop_us = 49500.000000f,
                    .verifier_m1_us = 96700.000000f,
                    .verifier_m4_us = 131900.000000f,
                    .verifier_m8_us = 131900.000000f,
                    .verifier_m16_us = 131900.000000f,
                    .has_exact_rows = false,
                },
                .pav = { .bin_count = 16u, .p0 = 0.353261f, .p1 = 0.353261f, .p2 = 0.432432f, .p3 = 0.432432f, .p4 = 0.432432f, .p5 = 0.432432f, .p6 = 0.495649f, .p7 = 0.495649f, .p8 = 0.495649f, .p9 = 0.495649f, .p10 = 0.495649f, .p11 = 0.495649f, .p12 = 0.495649f, .p13 = 0.602431f, .p14 = 0.768750f, .p15 = 0.932736f },
                .cuts = { .c0 = 0.000000f, .c1 = 66501.555092f, .c2 = 64473.535699f, .c3 = 66841.641282f, .c4 = 63367.363939f, .c5 = 67722.728950f, .c6 = 69110.368959f, .c7 = 67919.447863f, .c8 = 70764.080886f, .c9 = 69679.334194f, .c10 = 67089.017347f, .c11 = 68127.651340f, .c12 = 65636.873334f, .c13 = 69315.334212f, .c14 = 69315.334212f },
                .initial_lambda_tok_per_us = 0.000010677f,
                .ema_eta = 0.062500f,
                .prior_tokens = 4.000000f,
                .initial_depth = 2,
            };
        default: return {};
        }
    }
} // namespace llaminar2::mtp2
