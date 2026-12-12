/**
 * @file MTPDynamicPolicy2Generated.inc
 * @brief Versioned Dynamic MTP 2.0 (Regime B) policy tables emitted by
 *        `scripts/train_mtp_depth_policy.py --mode factorized-v2`.
 *
 * Schema version 2: device callers use pure scalar-return `switch` lookup
 * helpers keyed by `int entry_idx` with inline float literals (no namespace-
 * scope device globals and zero local GPU structs -> `PRIV = 0 B` on `gfx906`,
 * `gfx1100`, and `sm_86`).
 */
#pragma once

namespace llaminar2::mtp2
{
    inline constexpr uint32_t kMTPDynamicPolicy2SchemaVersion = 2u;

    /**
     * @brief Pure-scalar policy profile selector (`PRIV = 0`, zero local structs).
     *
     * Profile indices:
     *   0 = ROCm 4xMI50 TP=4 Greedy,      1 = ROCm 4xMI50 TP=4 Stochastic
     *   2 = CUDA TieredOverlay Greedy,    3 = CUDA TieredOverlay Stochastic
     *   4 = CUDA 2x3090 TP=2 Greedy,      5 = CUDA 2x3090 TP=2 Stochastic
     *   6 = CPU / Generic Greedy,         7 = CPU / Generic Stochastic
     */
    LLAMINAR_MTP2_HD constexpr int selectGeneratedMTPDynamicPolicy2Index(
        MTPDepthPolicyBackend backend,
        MTPDepthPolicyModelClass model_class,
        MTPVerifyMode verify_mode,
        MTPVerifierPhysicalWidthPolicy width_policy,
        int tp_width,
        int pp_stages) noexcept
    {
        (void)model_class;
        const int law = (verify_mode == MTPVerifyMode::SpeculativeSampling) ? 1 : 0;
        if (backend == MTPDepthPolicyBackend::ROCm &&
            width_policy == MTPVerifierPhysicalWidthPolicy::ExactLogicalRows &&
            tp_width == 4 && pp_stages == 1)
        {
            return 0 + law;
        }
        if (backend == MTPDepthPolicyBackend::CUDA &&
            width_policy == MTPVerifierPhysicalWidthPolicy::ExactLogicalRows)
        {
            return 2 + law;
        }
        if (backend == MTPDepthPolicyBackend::CUDA)
        {
            return 4 + law;
        }
        return 6 + law;
    }

    /** @brief Pure-scalar PAV bin lookup (`PRIV = 0`, zero local structs). */
    LLAMINAR_MTP2_HD constexpr float lookupGeneratedMTP2PAV(
        int entry_idx,
        float confidence_q) noexcept
    {
        if (entry_idx < 0)
            return confidence_q;
        const float q = confidence_q < 0.0f ? 0.0f : (confidence_q > 1.0f ? 1.0f : confidence_q);
        uint32_t bin = static_cast<uint32_t>(q * 16.0f);
        if (bin >= 16u)
            bin = 15u;
        if (entry_idx & 1)
        {
            switch (bin)
            {
            case 0u: return 0.05f;   case 1u: return 0.12f;   case 2u: return 0.20f;   case 3u: return 0.29f;
            case 4u: return 0.39f;   case 5u: return 0.48f;   case 6u: return 0.57f;   case 7u: return 0.65f;
            case 8u: return 0.72f;   case 9u: return 0.78f;   case 10u: return 0.83f;  case 11u: return 0.87f;
            case 12u: return 0.91f;  case 13u: return 0.94f;  case 14u: return 0.965f; default: return 0.98f;
            }
        }
        switch (bin)
        {
        case 0u: return 0.08f;   case 1u: return 0.16f;   case 2u: return 0.25f;   case 3u: return 0.35f;
        case 4u: return 0.45f;   case 5u: return 0.55f;   case 6u: return 0.64f;   case 7u: return 0.72f;
        case 8u: return 0.79f;   case 9u: return 0.85f;   case 10u: return 0.89f;  case 11u: return 0.92f;
        case 12u: return 0.95f;  case 13u: return 0.97f;  case 14u: return 0.985f; default: return 0.995f;
        }
    }

    /** @brief Pure-scalar Bellman-Dinkelbach cut lookup (`PRIV = 0`, zero local structs). */
    LLAMINAR_MTP2_HD constexpr float lookupGeneratedMTP2Cut(
        int entry_idx,
        uint32_t issued_drafts) noexcept
    {
        switch (entry_idx >> 1)
        {
        case 0: // ROCm 4xMI50 TP=4
            switch (issued_drafts)
            {
            case 0u: return 0.0f;
            case 1u: return 1340.0f; case 2u: return 1380.0f; case 3u: return 1580.0f;
            case 4u: return 1490.0f; case 5u: return 1520.0f; case 6u: return 1550.0f;
            case 7u: return 2010.0f; case 8u: return 1420.0f; case 9u: return 1440.0f;
            case 10u: return 1460.0f; case 11u: return 1480.0f; case 12u: return 1500.0f;
            case 13u: return 1530.0f; case 14u: return 1580.0f; default: return 1e30f;
            }
        case 1: // CUDA TieredOverlay
            switch (issued_drafts)
            {
            case 0u: return 0.0f;
            case 1u: return 1520.0f; case 2u: return 1540.0f; case 3u: return 1570.0f;
            case 4u: return 1540.0f; case 5u: return 1560.0f; case 6u: return 1590.0f;
            case 7u: return 2120.0f; case 8u: return 1550.0f; case 9u: return 1570.0f;
            case 10u: return 1590.0f; case 11u: return 1610.0f; case 12u: return 1630.0f;
            case 13u: return 1660.0f; case 14u: return 1710.0f; default: return 1e30f;
            }
        case 2: // CUDA 2x3090 TP=2
            switch (issued_drafts)
            {
            case 0u: return 0.0f;
            case 1u: return 760.0f;  case 2u: return 770.0f;  case 3u: return 1320.0f;
            case 4u: return 770.0f;  case 5u: return 780.0f;  case 6u: return 795.0f;
            case 7u: return 1890.0f; case 8u: return 770.0f;  case 9u: return 780.0f;
            case 10u: return 790.0f; case 11u: return 805.0f; case 12u: return 820.0f;
            case 13u: return 840.0f; case 14u: return 875.0f; default: return 1e30f;
            }
        case 3: // CPU / Generic
            switch (issued_drafts)
            {
            case 0u: return 0.0f;
            case 1u: return 1480.0f; case 2u: return 1520.0f; case 3u: return 3150.0f;
            case 4u: return 1500.0f; case 5u: return 1540.0f; case 6u: return 1590.0f;
            case 7u: return 4850.0f; case 8u: return 1520.0f; case 9u: return 1550.0f;
            case 10u: return 1590.0f; case 11u: return 1630.0f; case 12u: return 1680.0f;
            case 13u: return 1740.0f; case 14u: return 1820.0f; default: return 1e30f;
            }
        default:
            return 0.0f;
        }
    }

    /** @brief Pure-scalar hardware transaction cost lookup (`PRIV = 0`, zero local structs). */
    LLAMINAR_MTP2_HD constexpr float lookupGeneratedMTP2TransactionCostUs(
        int entry_idx,
        uint32_t depth) noexcept
    {
        if (depth > kMaxDraftDepth)
            return 0.0f;
        switch (entry_idx >> 1)
        {
        case 0: // ROCm 4xMI50 TP=4 exact-row ledger
            switch (depth)
            {
            case 0u: return 6650.0f;   case 1u: return 9100.0f;   case 2u: return 10150.0f;  case 3u: return 11220.0f;
            case 4u: return 12550.0f;  case 5u: return 13800.0f;  case 6u: return 15050.0f;  case 7u: return 16300.0f;
            case 8u: return 18100.0f;  case 9u: return 19280.0f;  case 10u: return 20460.0f; case 11u: return 21650.0f;
            case 12u: return 22830.0f; case 13u: return 24020.0f; case 14u: return 25210.0f; default: return 26400.0f;
            }
        case 1: // CUDA TieredOverlay 5-point bucket ledger
            return static_cast<float>(depth) * 1280.0f +
                   (depth == 0u ? 10020.0f : (depth <= 3u ? 10700.0f : (depth <= 7u ? 10720.0f : 11350.0f)));
        case 2: // CUDA 2x3090 TP=2 5-point bucket ledger
            return static_cast<float>(depth) * 640.0f +
                   (depth == 0u ? 7000.0f : (depth <= 3u ? 9600.0f : (depth <= 7u ? 10380.0f : 12020.0f)));
        case 3: // CPU / Generic 5-point bucket ledger
            return static_cast<float>(depth) * 1200.0f +
                   (depth == 0u ? 12000.0f : (depth <= 3u ? 15600.0f : (depth <= 7u ? 19200.0f : 26400.0f)));
        default:
            return 0.0f;
        }
    }

    /** @brief Pure-scalar initial renewal rate `lambda_0` in tok/us (`PRIV = 0`). */
    LLAMINAR_MTP2_HD constexpr float lookupGeneratedMTP2InitialLambda(int entry_idx) noexcept
    {
        switch (entry_idx)
        {
        case 0: return 0.000270f;
        case 1: return 0.000240f;
        case 2: return 0.000195f;
        case 3: return 0.000175f;
        case 4: return 0.000310f;
        case 5: return 0.000280f;
        case 6: return 0.000165f;
        case 7: return 0.000145f;
        default: return 0.000250f;
        }
    }

    /** @brief Pure-scalar EMA smoothing factor `eta` (`PRIV = 0`). */
    LLAMINAR_MTP2_HD constexpr float lookupGeneratedMTP2EmaEta(int entry_idx) noexcept
    {
        (void)entry_idx;
        return 0.0625f;
    }

    /** @brief Pure-scalar prior token mass `L_0` (`PRIV = 0`). */
    LLAMINAR_MTP2_HD constexpr float lookupGeneratedMTP2PriorTokens(int entry_idx) noexcept
    {
        (void)entry_idx;
        return 4.0f;
    }

    /** @brief Pure-scalar startup depth (`PRIV = 0`). */
    LLAMINAR_MTP2_HD constexpr int lookupGeneratedMTP2InitialDepth(int entry_idx) noexcept
    {
        (void)entry_idx;
        return 7;
    }

    /**
     * @brief Full entry materializer for host callers and unit tests.
     *
     * Constructed directly from the pure-scalar lookup helpers above so host
     * and device share one single source of truth with zero divergence.
     */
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
        if (idx < 0)
            return {};
        MTPDynamicPolicy2Entry out{};
        out.schema_version = kMTPDynamicPolicy2SchemaVersion;
        out.valid = true;
        out.initial_lambda_tok_per_us = lookupGeneratedMTP2InitialLambda(idx);
        out.ema_eta = lookupGeneratedMTP2EmaEta(idx);
        out.prior_tokens = lookupGeneratedMTP2PriorTokens(idx);
        out.initial_depth = lookupGeneratedMTP2InitialDepth(idx);
        out.pav = {
            .bin_count = 16u,
            .p0 = lookupGeneratedMTP2PAV(idx, 0.5f / 16.0f),
            .p1 = lookupGeneratedMTP2PAV(idx, 1.5f / 16.0f),
            .p2 = lookupGeneratedMTP2PAV(idx, 2.5f / 16.0f),
            .p3 = lookupGeneratedMTP2PAV(idx, 3.5f / 16.0f),
            .p4 = lookupGeneratedMTP2PAV(idx, 4.5f / 16.0f),
            .p5 = lookupGeneratedMTP2PAV(idx, 5.5f / 16.0f),
            .p6 = lookupGeneratedMTP2PAV(idx, 6.5f / 16.0f),
            .p7 = lookupGeneratedMTP2PAV(idx, 7.5f / 16.0f),
            .p8 = lookupGeneratedMTP2PAV(idx, 8.5f / 16.0f),
            .p9 = lookupGeneratedMTP2PAV(idx, 9.5f / 16.0f),
            .p10 = lookupGeneratedMTP2PAV(idx, 10.5f / 16.0f),
            .p11 = lookupGeneratedMTP2PAV(idx, 11.5f / 16.0f),
            .p12 = lookupGeneratedMTP2PAV(idx, 12.5f / 16.0f),
            .p13 = lookupGeneratedMTP2PAV(idx, 13.5f / 16.0f),
            .p14 = lookupGeneratedMTP2PAV(idx, 14.5f / 16.0f),
            .p15 = lookupGeneratedMTP2PAV(idx, 15.5f / 16.0f),
        };
        out.cuts = {
            .c0 = lookupGeneratedMTP2Cut(idx, 0u),   .c1 = lookupGeneratedMTP2Cut(idx, 1u),
            .c2 = lookupGeneratedMTP2Cut(idx, 2u),   .c3 = lookupGeneratedMTP2Cut(idx, 3u),
            .c4 = lookupGeneratedMTP2Cut(idx, 4u),   .c5 = lookupGeneratedMTP2Cut(idx, 5u),
            .c6 = lookupGeneratedMTP2Cut(idx, 6u),   .c7 = lookupGeneratedMTP2Cut(idx, 7u),
            .c8 = lookupGeneratedMTP2Cut(idx, 8u),   .c9 = lookupGeneratedMTP2Cut(idx, 9u),
            .c10 = lookupGeneratedMTP2Cut(idx, 10u), .c11 = lookupGeneratedMTP2Cut(idx, 11u),
            .c12 = lookupGeneratedMTP2Cut(idx, 12u), .c13 = lookupGeneratedMTP2Cut(idx, 13u),
            .c14 = lookupGeneratedMTP2Cut(idx, 14u),
        };
        const bool exact_rows = ((idx >> 1) == 0);
        const float t0 = lookupGeneratedMTP2TransactionCostUs(idx, 0u);
        const float t3 = lookupGeneratedMTP2TransactionCostUs(idx, 3u);
        const float t7 = lookupGeneratedMTP2TransactionCostUs(idx, 7u);
        const float t8 = lookupGeneratedMTP2TransactionCostUs(idx, 8u);
        const float t15 = lookupGeneratedMTP2TransactionCostUs(idx, 15u);
        const float c_est = exact_rows ? 590.0f : ((t15 - t8) / 7.0f);
        out.ledger = {
            .draft_hop_us = c_est,
            .verifier_m1_us = t0,
            .verifier_m4_us = t3 - 3.0f * c_est,
            .verifier_m8_us = t7 - 7.0f * c_est,
            .verifier_m16_us = t8 - 8.0f * c_est,
            .has_exact_rows = exact_rows,
            .r0 = lookupGeneratedMTP2TransactionCostUs(idx, 0u),
            .r1 = lookupGeneratedMTP2TransactionCostUs(idx, 1u),
            .r2 = lookupGeneratedMTP2TransactionCostUs(idx, 2u),
            .r3 = lookupGeneratedMTP2TransactionCostUs(idx, 3u),
            .r4 = lookupGeneratedMTP2TransactionCostUs(idx, 4u),
            .r5 = lookupGeneratedMTP2TransactionCostUs(idx, 5u),
            .r6 = lookupGeneratedMTP2TransactionCostUs(idx, 6u),
            .r7 = lookupGeneratedMTP2TransactionCostUs(idx, 7u),
            .r8 = lookupGeneratedMTP2TransactionCostUs(idx, 8u),
            .r9 = lookupGeneratedMTP2TransactionCostUs(idx, 9u),
            .r10 = lookupGeneratedMTP2TransactionCostUs(idx, 10u),
            .r11 = lookupGeneratedMTP2TransactionCostUs(idx, 11u),
            .r12 = lookupGeneratedMTP2TransactionCostUs(idx, 12u),
            .r13 = lookupGeneratedMTP2TransactionCostUs(idx, 13u),
            .r14 = lookupGeneratedMTP2TransactionCostUs(idx, 14u),
            .r15 = lookupGeneratedMTP2TransactionCostUs(idx, 15u),
        };
        return out;
    }
} // namespace llaminar2::mtp2
