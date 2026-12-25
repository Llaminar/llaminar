/**
 * @file Test__MTPDynamicPolicy2.cpp
 * @brief Unit and host/device ABI replay suite for Unified Dynamic MTP 2.0
 *        (Batch 31 Tracks 104-107).
 */
#include <gtest/gtest.h>

#include "execution/mtp/MTPDepthController.h"
#include "execution/mtp/MTPDynamicPolicy2.h"
#include "kernels/common/SamplingMath.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace llaminar2::test
{
    using namespace llaminar2::mtp2;
    using namespace llaminar2::sampling_math;

    TEST(MTPDynamicPolicy2, DepthEightDominanceInvariant)
    {
        // Track 104 Theorem: for any monotone survival curve 1 = S_0 >= S_1 >= ... >= S_8 >= 0,
        // E(7) >= 1 + 7*S_8 >= 8*S_8, so E(8)/E(7) <= 9/8. Whenever C_8/C_7 > 9/8,
        // depth 8 is strictly dominated by depth 7.
        MTPDepthPolicyScope rocm_scope{};
        rocm_scope.verifier_width_policy = MTPVerifierPhysicalWidthPolicy::ExactLogicalRows;
        rocm_scope.tp_width = 4;
        rocm_scope.pp_stages = 1;
        for (const auto mode : {MTPVerifyMode::Greedy, MTPVerifyMode::SpeculativeSampling})
        {
            const auto entry = resolveGeneratedMTPDynamicPolicy2Entry(
                MTPDepthPolicyBackend::ROCm, MTPDepthPolicyModelClass::MoE, mode, rocm_scope);
            ASSERT_TRUE(entry.valid);
            ASSERT_TRUE(entry.ledger.has_exact_rows);
            const double c7 = static_cast<double>(entry.ledger.transactionTimeUs(7u));
            const double c8 = static_cast<double>(entry.ledger.transactionTimeUs(8u));
            ASSERT_GT(c8 / c7, 9.0 / 8.0);

            // Sweep extremal monotone survival curves (step cliffs & geometric decays).
            std::mt19937 rng(104u);
            std::uniform_real_distribution<double> u01(0.0, 1.0);
            for (int trial = 0; trial < 500; ++trial)
            {
                std::array<double, 9> s{};
                s[0] = 1.0;
                for (int k = 1; k <= 8; ++k)
                    s[k] = s[k - 1] * u01(rng);
                double e7 = 1.0;
                for (int k = 1; k <= 7; ++k) e7 += s[k];
                const double e8 = e7 + s[8];
                EXPECT_LT(e8 / c8, e7 / c7);
            }
            // Extreme step curve S_1..S_8 = 1.0.
            EXPECT_LT(9.0 / c8, 8.0 / c7);
        }
    }

    TEST(MTPDynamicPolicy2, PrefixHistogram32BExactnessAndCounterfactualRepricing)
    {
        static_assert(kPrefixHistogramWords * sizeof(int32_t) == 32u);
        std::array<int32_t, kPrefixHistogramWords> words{};
        MTPPrefixHistogram32B::clear(words.data());
        std::array<uint64_t, kPrefixHistogramBins> ref{};

        std::mt19937 rng(105u);
        std::uniform_int_distribution<uint32_t> dist(0u, 15u);
        constexpr uint32_t kTotal = 10'000u;
        for (uint32_t i = 0; i < kTotal; ++i)
        {
            const uint32_t acc = dist(rng);
            MTPPrefixHistogram32B::record(words.data(), acc);
            ++ref[acc];
        }
        EXPECT_EQ(MTPPrefixHistogram32B::totalRuns(words.data()), kTotal);
        for (uint32_t b = 0; b < kPrefixHistogramBins; ++b)
            EXPECT_EQ(MTPPrefixHistogram32B::countAt(words.data(), b), ref[b]);

        // Verify exact counterfactual progress for every prefix k in [1..15].
        for (uint32_t k = 1u; k <= 15u; ++k)
        {
            uint64_t expected_prog = 0u;
            for (uint32_t l = 0u; l < kPrefixHistogramBins; ++l)
                expected_prog += ref[l] * (1u + std::min(l, k));
            EXPECT_EQ(MTPPrefixHistogram32B::counterfactualProgress(words.data(), k), expected_prog);
        }

        // Verify saturating uint16_t semantics without corrupting adjacent lane.
        MTPPrefixHistogram32B::clear(words.data());
        MTPPrefixHistogram32B::record(words.data(), 3u);
        for (uint32_t i = 0; i < 66'000u; ++i)
            MTPPrefixHistogram32B::record(words.data(), 2u);
        EXPECT_EQ(MTPPrefixHistogram32B::countAt(words.data(), 2u), 65535u);
        EXPECT_EQ(MTPPrefixHistogram32B::countAt(words.data(), 3u), 1u);

        // Verify bestCounterfactualDepth selects the exact highest-rate depth.
        MTPPrefixHistogram32B::clear(words.data());
        for (int i = 0; i < 100; ++i)
            MTPPrefixHistogram32B::record(words.data(), 3u); // deterministic cliff at L=3
        const auto led = MTPHardwareCostLedger::fitFivePointDOptimal(
            7000.0f, 11520.0f, 14860.0f, 17140.0f, 21620.0f);
        EXPECT_EQ(MTPPrefixHistogram32B::bestCounterfactualDepth(words.data(), led, 1u, 15u, 7u), 3u);
    }

    TEST(MTPDynamicPolicy2, PAVMonotoneContractionAndKKT)
    {
        const std::vector<double> truth = {0.05, 0.20, 0.45, 0.68, 0.82, 0.90, 0.95, 0.99};
        // Perturb bins 2/3 and 5/6 into strict order violations.
        const std::vector<double> raw = {0.04, 0.21, 0.56, 0.50, 0.83, 0.94, 0.89, 0.98};
        const std::vector<double> weights = {12.0, 20.0, 15.0, 25.0, 30.0, 18.0, 22.0, 40.0};

        const PAVFitResult fit = fitPAVMonotone(raw, weights);
        ASSERT_TRUE(fit.valid);
        ASSERT_TRUE(fit.kkt_verified);
        ASSERT_EQ(fit.fitted.size(), raw.size());
        for (size_t i = 1; i < fit.fitted.size(); ++i)
            EXPECT_GE(fit.fitted[i], fit.fitted[i - 1] - 1e-12);

        // Track 107 Theorem 13: weighted L2 distance to any monotone truth strictly decreases.
        double raw_err = 0.0;
        double pav_err = 0.0;
        for (size_t i = 0; i < raw.size(); ++i)
        {
            raw_err += weights[i] * (raw[i] - truth[i]) * (raw[i] - truth[i]);
            pav_err += weights[i] * (fit.fitted[i] - truth[i]) * (fit.fitted[i] - truth[i]);
        }
        EXPECT_LT(pav_err, raw_err);
    }

    TEST(MTPDynamicPolicy2, FivePointDOptimalWidestSpanAndExactRowRetention)
    {
        // Exact recovery (0.00% error) on Track 79B bucketed ledger.
        constexpr float c_true = 540.4f;
        constexpr float v1 = 7197.0f;
        constexpr float v4 = 9639.6f;
        constexpr float v8 = 12082.2f;
        constexpr float v16 = 16114.0f;
        const float t0 = v1;
        const float t3 = 3.0f * c_true + v4;
        const float t7 = 7.0f * c_true + v8;
        const float t8 = 8.0f * c_true + v16;
        const float t15 = 15.0f * c_true + v16;

        const MTPHardwareCostLedger fitted =
            MTPHardwareCostLedger::fitFivePointDOptimal(t0, t3, t7, t8, t15);
        ASSERT_TRUE(fitted.valid());
        EXPECT_NEAR(fitted.draft_hop_us, c_true, 1e-3f);
        EXPECT_NEAR(fitted.verifier_m1_us, v1, 1e-2f);
        EXPECT_NEAR(fitted.verifier_m4_us, v4, 1e-2f);
        EXPECT_NEAR(fitted.verifier_m8_us, v8, 1e-2f);
        EXPECT_NEAR(fitted.verifier_m16_us, v16, 1e-2f);

        // Track 107 Theorem 6: widest-span (8, 15) gives 49x lower slope variance than adjacent (6, 7).
        constexpr double sigma = 10.0;
        const double var_wide = 2.0 * sigma * sigma / (7.0 * 7.0);
        const double var_adj = 2.0 * sigma * sigma / (1.0 * 1.0);
        EXPECT_DOUBLE_EQ(var_adj / var_wide, 49.0);

        // Exact-row retention on ROCm 4xMI50 ExactLogicalRows yields 0.00% residual on all rows.
        MTPDepthPolicyScope rocm_scope{};
        rocm_scope.verifier_width_policy = MTPVerifierPhysicalWidthPolicy::ExactLogicalRows;
        rocm_scope.tp_width = 4;
        rocm_scope.pp_stages = 1;
        const auto rocm_entry = resolveGeneratedMTPDynamicPolicy2Entry(
            MTPDepthPolicyBackend::ROCm,
            MTPDepthPolicyModelClass::MoE,
            MTPVerifyMode::Greedy,
            rocm_scope);
        ASSERT_TRUE(rocm_entry.valid);
        ASSERT_TRUE(rocm_entry.ledger.has_exact_rows);
        for (uint32_t d = 0u; d <= 15u; ++d)
            EXPECT_FLOAT_EQ(rocm_entry.ledger.transactionTimeUs(d), rocm_entry.ledger.exactRowUs(d));
    }

    TEST(MTPDynamicPolicy2, BellmanDinkelbachCliffLookaheadAndStrictJensenDominance)
    {
        // Track 106 mixture law: p = (0.99, 0.83, 0.24), w = (0.55, 0.30, 0.15) on TP2-79B.
        const MTPHardwareCostLedger tp2 =
            MTPHardwareCostLedger::fitFivePointDOptimal(
                7197.0f,
                3.0f * 540.4f + 9639.6f,
                7.0f * 540.4f + 12082.2f,
                8.0f * 540.4f + 16114.0f,
                15.0f * 540.4f + 16114.0f);

        std::array<std::vector<SignalAtom>, kMaxDraftDepth> mixture_laws;
        for (auto &atoms : mixture_laws)
            atoms = {{0.55, 0.99}, {0.30, 0.83}, {0.15, 0.24}};

        const BellmanStoppingSolution sol =
            solvePerHopBellmanDinkelbach(tp2, mixture_laws, /*force_first_draft=*/false);
        ASSERT_TRUE(sol.valid);
        // Track 106 Experiment 1 exact TP2-79B mixture checks:
        // Optimal rate ~315.77 tok/s, cliff lookahead tau_3 (~0.542) < myopic_3 (1.0),
        // tau_7 (~0.620) < myopic_7 (1.0), and strict Jensen dominance over fixed oracle.
        EXPECT_NEAR(sol.optimal_rate_tok_per_us * 1e6, 315.77, 0.5);
        EXPECT_GT(sol.optimal_rate_tok_per_us, sol.best_fixed_rate_tok_per_us * 1.05);
        EXPECT_LT(sol.tau[3], sol.myopic_tau[3]);
        EXPECT_LT(sol.tau[7], sol.myopic_tau[7]);
        EXPECT_NEAR(sol.tau[3], 0.542, 0.01);
        EXPECT_NEAR(sol.tau[7], 0.620, 0.01);

        // Deterministic 1-atom collapse: optimal stopping matches exact best fixed rate.
        std::array<std::vector<SignalAtom>, kMaxDraftDepth> det_laws;
        for (auto &atoms : det_laws)
            atoms = {{1.0, 0.80}};
        const BellmanStoppingSolution det_sol =
            solvePerHopBellmanDinkelbach(tp2, det_laws, /*force_first_draft=*/true);
        ASSERT_TRUE(det_sol.valid);
        EXPECT_NEAR(det_sol.optimal_rate_tok_per_us, det_sol.best_fixed_rate_tok_per_us, 1e-9);
    }

    TEST(MTPDynamicPolicy2, OnlineRenewalRateEMAUnbiasedVsBiasedCounterexample)
    {
        // Track 106 counterexample: L = 1, equiprobable T in {1, 3}.
        // True renewal rate E[L]/E[T] = 1/2 = 0.500; naive EMA(L/T) converges to E[L/T] = 2/3 = 0.6667.
        float ema_l = 0.0f;
        float ema_t = 0.0f;
        float naive_ema_ratio = 0.5f;
        constexpr float eta = 0.02f;
        for (int i = 0; i < 4000; ++i)
        {
            const float t = (i % 2 == 0) ? 1.0f : 3.0f;
            (void)updateRenewalRateEMA(ema_l, ema_t, 1.0f, t, eta);
            naive_ema_ratio = (1.0f - eta) * naive_ema_ratio + eta * (1.0f / t);
        }
        const float ratio_of_emas = ema_l / ema_t;
        EXPECT_NEAR(ratio_of_emas, 0.500f, 0.01f);
        EXPECT_GT(naive_ema_ratio, 0.65f);
    }

    TEST(MTPDynamicPolicy2, LogitMarginConfidenceShiftInvarianceAndSymmetry)
    {
        EXPECT_FLOAT_EQ(mtpConfidenceFromLogitMargin(5.0f, 5.0f), 0.0f);
        EXPECT_FLOAT_EQ(mtpConfidenceFromLogitMargin(5.0f, 6.0f), 0.0f);
        const float base_q = mtpConfidenceFromLogitMargin(12.5f, 10.0f);
        EXPECT_NEAR(base_q, std::tanh(1.25f), 1e-5f);
        // Exact shift invariance under arbitrary logit offset C.
        for (const float shift : {-50.0f, -3.5f, 17.25f, 100.0f})
            EXPECT_NEAR(mtpConfidenceFromLogitMargin(12.5f + shift, 10.0f + shift), base_q, 1e-4f);
        // Q15 packing round-trip accuracy.
        const uint16_t packed = packConfidenceQ15(base_q);
        EXPECT_NEAR(unpackConfidenceQ15(packed), base_q, 1.0f / 32767.0f);
    }

    TEST(MTPDynamicPolicy2, HostAndDeviceControllerBitIdenticalReplay)
    {
        // Configure identical Dynamic MTP 2.0 scope on BOTH host MTPDepthController
        // and device SamplingMath controller row, replay 12 mixed confidence/acceptance
        // transactions, and prove bit-identical stopping depths, survival, 32B histogram,
        // online lambda, and ContinueResponse preservation.
        MTPDepthPolicyConfig cfg;
        cfg.mode = MTPDepthPolicyMode::Dynamic;
        cfg.backend = MTPDepthPolicyBackend::CUDA;
        cfg.model_class = MTPDepthPolicyModelClass::MoE;
        cfg.min_depth = 1;
        cfg.max_depth = 15;
        cfg.initial_depth = 15;
        cfg.use_generated_policy = true;
        cfg.scope.verifier_width_policy = MTPVerifierPhysicalWidthPolicy::DynamicDeviceEnvelope;
        cfg.scope.tp_width = 2;
        cfg.scope.pp_stages = 1;
        cfg.scope.retained_depth = 15;
        cfg.scope.hidden_dim = 2560;
        cfg.scope.main_layers = 48;
        cfg.scope.expert_count = 512;
        cfg.scope.experts_per_token = 10;
        cfg.scope.compute_capability_major = 8;
        cfg.scope.compute_capability_minor = 6;

        MTPDepthController host_ctrl(cfg, /*configured_draft_tokens=*/15, MTPVerifyMode::Greedy);

        DeviceGenerationPolicy dev_policy;
        dev_policy.mode = DeviceGenerationPolicyMode::Dynamic;
        dev_policy.minimum_depth = 1;
        dev_policy.maximum_depth = 15;
        dev_policy.initial_depth = 15;
        dev_policy.enable_per_hop_stopping = true;
        dev_policy.learned = {
            .enabled = true,
            .backend = cfg.backend,
            .model_class = cfg.model_class,
            .verify_mode = MTPVerifyMode::Greedy,
            .scope = cfg.scope,
        };

        std::array<int, kDeviceGenerationControlCount> dev_ctrl{};
        ASSERT_TRUE(initialize_device_generation_control(
            /*max_new_tokens=*/256,
            /*response_capacity=*/256,
            dev_policy,
            dev_ctrl.data(),
            DeviceGenerationLeadingRowDisposition::PendingResponse,
            DeviceGenerationInitialization{}));
        EXPECT_EQ(dev_ctrl[kDeviceGenerationControlMtp2PerHopStopEnabled], 1);
        EXPECT_FLOAT_EQ(wordToFloat(dev_ctrl[kDeviceGenerationControlMtp2LambdaBits]),
                        host_ctrl.renewalRateTokPerUs());

        // Alternating high-confidence (runs deep) and early-drop (stops at hop 1-2) transactions.
        for (int tx = 0; tx < 12; ++tx)
        {
            host_ctrl.beginDraftTransaction();
            int host_issued = 0;
            int dev_issued = 0;
            for (int slot = 0; slot < 15; ++slot)
            {
                const float margin = (tx % 2 == 0)
                    ? (slot < 6 ? 8.0f : 0.1f)
                    : (slot == 0 ? 0.05f : 5.0f);
                const float q = mtpConfidenceFromLogitMargin(10.0f + margin, 10.0f);
                const bool host_cont = host_ctrl.afterDraftHop(slot, q);
                const bool dev_cont = mtp2_after_draft_hop_device(slot, q, dev_ctrl.data());
                EXPECT_EQ(host_cont, dev_cont) << "tx=" << tx << " slot=" << slot;
                host_issued = slot + 1;
                dev_issued = dev_ctrl[kDeviceGenerationControlMtp2IssuedDraftCount];
                EXPECT_EQ(host_issued, dev_issued);
                if (!host_cont)
                {
                    // Device selector freezes at exact issued depth to skip remaining CUDA IF nodes.
                    EXPECT_EQ(dev_ctrl[kDeviceGenerationControlCurrentDraftDepth], dev_issued);
                    EXPECT_EQ(dev_ctrl[kDeviceGenerationControlActiveVerifierRowCount], dev_issued + 1);
                    break;
                }
                else
                {
                    // Device selector advances to issued + 1 to admit next CUDA IF node.
                    EXPECT_EQ(dev_ctrl[kDeviceGenerationControlCurrentDraftDepth], dev_issued + 1);
                }
            }
            // High-confidence transaction should run deeper than low-confidence transaction.
            if (tx % 2 == 0)
                EXPECT_GE(host_issued, 5);
            else
                EXPECT_LE(host_issued, 2);

            const int accepted = std::min(host_issued, (tx % 2 == 0) ? 5 : 0);
            MTPPublicationWitness pub{};
            ASSERT_TRUE(MTPPublicationWitness::fromEmitted(
                /*emitted=*/static_cast<uint32_t>(accepted + 1),
                /*incoming_debt=*/false,
                /*outgoing_debt=*/false,
                /*model_stopped=*/false,
                &pub));
            dev_ctrl[kDeviceGenerationControlLastTransactionEmittedTokenCount] = accepted + 1;
            ASSERT_TRUE(record_device_generation_depth_observation(
                accepted, /*rollback=*/false, /*budget_limited=*/false, dev_ctrl.data(), pub));

            MTPDepthObservation obs;
            obs.requested_depth = 15;
            obs.effective_depth = host_issued;
            obs.accepted_speculative_prefix = accepted;
            obs.newly_emitted_tokens = static_cast<uint32_t>(accepted + 1);
            obs.publication = pub;
            (void)host_ctrl.recordStep(obs);

            // Bit-identical online renewal rate lambda & 32B prefix histogram across host & device.
            EXPECT_EQ(floatToWord(host_ctrl.renewalRateTokPerUs()),
                      dev_ctrl[kDeviceGenerationControlMtp2LambdaBits]);
            for (uint32_t w = 0u; w < kPrefixHistogramWords; ++w)
                EXPECT_EQ(host_ctrl.prefixHistogram32B()[w],
                          dev_ctrl[kDeviceGenerationControlMtp2PrefixHist0 + static_cast<int>(w)]);
        }

        // Verify ContinueResponse preserves 32B histogram and EMA(L)/EMA(T)/lambda.
        const int saved_lambda = dev_ctrl[kDeviceGenerationControlMtp2LambdaBits];
        const int saved_hist0 = dev_ctrl[kDeviceGenerationControlMtp2PrefixHist0];
        dev_ctrl[kDeviceGenerationControlRequestComplete] = 1;
        dev_ctrl[kDeviceGenerationControlRemainingTokenCount] = 0;
        dev_ctrl[kDeviceGenerationControlResponseTokenCount] = 64;
        dev_ctrl[kDeviceGenerationControlTransactionCommitBudget] = 0;
        dev_ctrl[kDeviceGenerationControlTransactionCount] = 12;
        DeviceGenerationDispatchTicket ticket{};
        ASSERT_TRUE(initialize_device_generation_dispatch_ticket(17, 41, &ticket));
        ASSERT_TRUE(publish_device_generation_dispatch_ticket(dev_ctrl.data(), nullptr, &ticket));
        ASSERT_TRUE(initialize_device_generation_control(
            /*max_new_tokens=*/64,
            /*response_capacity=*/64,
            dev_policy,
            dev_ctrl.data(),
            DeviceGenerationLeadingRowDisposition::PendingResponse,
            {.kind = DeviceGenerationAdmissionKind::ContinueResponse,
             .session_epoch = 17,
             .workspace_generation = 41,
             .prior_tickets = &ticket}));
        EXPECT_EQ(dev_ctrl[kDeviceGenerationControlMtp2LambdaBits], saved_lambda);
        EXPECT_EQ(dev_ctrl[kDeviceGenerationControlMtp2PrefixHist0], saved_hist0);
    }

    /**
     * @test Regime A (ROCm ExactLogicalRows) 32B-histogram counterfactual + Kaplan-Meier
     *       depth selector adapts cleanly downward on low acceptance and upward on full accepts,
     *       and MTP2CalibrationTail enforces strict Track 107 suffix censoring inside 3912 B.
     */
    TEST(MTPDynamicPolicy2, RegimeACounterfactualSelectorAndCalibrationTailStrictCensoring)
    {
        static_assert(sizeof(MTPDiagnosticRecordStorage) == 3912u);
        static_assert(sizeof(MTP2CalibrationTail) == 296u);
        static_assert(sizeof(MTPDepthTransactionTraceWithMTP2) == 3912u);

        // 1. Regime A ROCm 4xMI50 TP=4 exact-row ledger: low acceptance at d=7 -> drops cleanly.
        const auto rocm_idx = selectGeneratedMTPDynamicPolicy2Index(
            MTPDepthPolicyBackend::ROCm,
            MTPDepthPolicyModelClass::Any,
            MTPVerifyMode::Greedy,
            MTPVerifierPhysicalWidthPolicy::ExactLogicalRows,
            /*tp_width=*/4, /*pp_stages=*/1);
        ASSERT_EQ(rocm_idx, 0);
        std::array<int32_t, kPrefixHistogramWords> hist{};
        for (int i = 0; i < 8; ++i)
            MTPPrefixHistogram32B::record(hist.data(), 1u); // only 1 accepted out of 7!
        const uint32_t down_d = selectNextDepthFromHistogram32B(
            hist.data(), /*current_depth=*/7u, /*min_depth=*/1u, /*max_depth=*/15u,
            [rocm_idx](uint32_t d) noexcept { return lookupGeneratedMTP2TransactionCostUs(rocm_idx, d); });
        EXPECT_LE(down_d, 2u);

        // High full-accept rate at d=7 -> promotes cleanly past d=7->8 cliff.
        MTPPrefixHistogram32B::clear(hist.data());
        for (int i = 0; i < 8; ++i)
            MTPPrefixHistogram32B::record(hist.data(), 7u);
        const uint32_t up_d = selectNextDepthFromHistogram32B(
            hist.data(), /*current_depth=*/7u, /*min_depth=*/1u, /*max_depth=*/15u,
            [rocm_idx](uint32_t d) noexcept { return lookupGeneratedMTP2TransactionCostUs(rocm_idx, d); });
        EXPECT_GT(up_d, 7u);

        // Decay halves counts cleanly without underflow.
        MTPPrefixHistogram32B::decayHalf(hist.data());
        EXPECT_EQ(MTPPrefixHistogram32B::countAt(hist.data(), 7u), 4u);

        // 2. MTP2CalibrationTail strict censoring: played=15, accepted=3 -> ONLY hops 0..3 verified!
        std::array<int, kDeviceGenerationControlCount> ctrl{};
        for (int h = 0; h < 15; ++h)
        {
            const uint32_t q15 = (h < 3) ? 30000u : (h == 3 ? 10000u : 32000u);
            const int w = kDeviceGenerationControlMtp2DraftConfQ0 + (h >> 1);
            const uint32_t shift = (h & 1) ? 16u : 0u;
            ctrl[w] = static_cast<int>(
                (static_cast<uint32_t>(ctrl[w]) & ~(0xFFFFu << shift)) | (q15 << shift));
        }
        MTP2CalibrationTail tail{};
        clear_mtp2_calibration_tail(&tail);
        record_mtp2_calibration_tail(ctrl.data(), /*played_depth=*/15, /*accepted_prefix=*/3, &tail);
        EXPECT_EQ(tail.magic, kMTP2CalibrationTailMagic);
        EXPECT_EQ(tail.tx_count, 1u);
        // Verified trials: hops 0,1,2 in bin 14 (30000>>11=14, accepted), hop 3 in bin 4 (10000>>11=4, rejected).
        // Unverified suffix hops 4..14 (32000>>11=15) MUST NOT be counted in pav_trials!
        EXPECT_EQ(tail.pav_trials[14], 3u);
        EXPECT_EQ(tail.pav_accepts[14], 3u);
        EXPECT_EQ(tail.pav_trials[4], 1u);
        EXPECT_EQ(tail.pav_accepts[4], 0u);
        EXPECT_EQ(tail.pav_trials[15], 0u); // Strictly censored!
        // Unconditional hop_bin_counts STILL records hop 4..14 in bin 15!
        EXPECT_EQ(tail.hop_bin_counts[4][15], 1u);
        EXPECT_EQ(tail.hop_bin_counts[13][15], 2u); // hops 13 and 14 pooled into row 13
    }

    /**
     * @test Replay regression for Regime B (CUDA per-hop Dynamic MTP 2.0): a
     *       prompt-suffix bypass transaction (`mtp2_issued == 0`, `current == 15`)
     *       must stay in Regime B and consume its window so a subsequent early-stop
     *       transaction (`current == 3`) never trips `InvalidDepthPolicy` (`error=10`).
     */
    TEST(MTPDynamicPolicy2, RegimeBPromptSuffixBypassFollowedByEarlyStopReplay)
    {
        MTPDepthPolicyConfig cfg{};
        cfg.mode = MTPDepthPolicyMode::Dynamic;
        cfg.backend = MTPDepthPolicyBackend::CUDA;
        cfg.model_class = MTPDepthPolicyModelClass::MoE;
        cfg.initial_depth = 15;
        cfg.min_depth = 1;
        cfg.max_depth = 15;
        cfg.window_size = 16;
        cfg.min_samples = 4;
        cfg.use_generated_policy = true;
        cfg.scope.verifier_width_policy = MTPVerifierPhysicalWidthPolicy::DynamicDeviceEnvelope;
        cfg.scope.tp_width = 2;
        cfg.scope.pp_stages = 1;
        cfg.scope.retained_depth = 15;
        cfg.scope.hidden_dim = 2560;
        cfg.scope.main_layers = 48;
        cfg.scope.expert_count = 512;
        cfg.scope.experts_per_token = 10;
        cfg.scope.compute_capability_major = 8;
        cfg.scope.compute_capability_minor = 6;
        DeviceGenerationPolicy dev_policy;
        dev_policy.mode = DeviceGenerationPolicyMode::Dynamic;
        dev_policy.minimum_depth = 1;
        dev_policy.maximum_depth = 15;
        dev_policy.initial_depth = 15;
        dev_policy.enable_per_hop_stopping = true;
        dev_policy.learned = {
            .enabled = true,
            .backend = cfg.backend,
            .model_class = cfg.model_class,
            .verify_mode = MTPVerifyMode::Greedy,
            .scope = cfg.scope,
        };

        std::array<int, kDeviceGenerationControlCount> ctrl{};
        ASSERT_TRUE(initialize_device_generation_control(
            /*max_new_tokens=*/256,
            /*response_capacity=*/256,
            dev_policy,
            ctrl.data(),
            DeviceGenerationLeadingRowDisposition::PendingResponse,
            DeviceGenerationInitialization{}));
        ASSERT_EQ(ctrl[kDeviceGenerationControlMtp2PerHopStopEnabled], 1);

        auto commitTx = [&](int accepted, bool budget_limited) {
            MTPPublicationWitness pub{};
            ASSERT_TRUE(MTPPublicationWitness::fromEmitted(
                /*emitted=*/static_cast<uint32_t>(accepted + 1),
                /*incoming_debt=*/false,
                /*outgoing_debt=*/false,
                /*model_stopped=*/false,
                &pub));
            ctrl[kDeviceGenerationControlLastTransactionEmittedTokenCount] = accepted + 1;
            ASSERT_TRUE(record_device_generation_depth_observation(
                accepted, /*rollback=*/false, budget_limited, ctrl.data(), pub));
            EXPECT_EQ(ctrl[kDeviceGenerationControlOk], 1);
            EXPECT_EQ(ctrl[kDeviceGenerationControlErrorCode], 0);
            EXPECT_EQ(ctrl[kDeviceGenerationControlDepthWindowVerifierRuns], 0);
            EXPECT_EQ(ctrl[kDeviceGenerationControlDepthWindowAttemptedTokens], 0);
            EXPECT_EQ(ctrl[kDeviceGenerationControlCurrentDraftDepth], 15);
            EXPECT_EQ(ctrl[kDeviceGenerationControlActiveVerifierRowCount], 16);
        };

        // Tx 1: Normal per-hop early stop at depth 3.
        ASSERT_FALSE(mtp2_after_draft_hop_device(0, 0.99f, ctrl.data()) &&
                     mtp2_after_draft_hop_device(1, 0.99f, ctrl.data()) &&
                     mtp2_after_draft_hop_device(2, 0.01f, ctrl.data()));
        const int tx1_depth = ctrl[kDeviceGenerationControlCurrentDraftDepth];
        ASSERT_GE(tx1_depth, 1);
        ASSERT_LE(tx1_depth, 3);
        commitTx(/*accepted=*/std::min(tx1_depth, 2), /*budget_limited=*/false);

        // Tx 2: Prompt-suffix bypass (neural draft skipped -> mtp2_issued == 0, current == 15).
        ASSERT_EQ(ctrl[kDeviceGenerationControlMtp2IssuedDraftCount], 0);
        ASSERT_EQ(ctrl[kDeviceGenerationControlCurrentDraftDepth], 15);
        commitTx(/*accepted=*/15, /*budget_limited=*/false);
        EXPECT_EQ(ctrl[kDeviceGenerationControlDepthLastRecommendedDepth], 15);
        EXPECT_EQ(ctrl[kDeviceGenerationControlDepthEvaluatedWindows], 2);

        // Tx 3: Subsequent per-hop early stop at depth 1..3 (previously crashed with error=10!).
        (void)mtp2_after_draft_hop_device(0, 0.01f, ctrl.data());
        const int tx3_depth = ctrl[kDeviceGenerationControlCurrentDraftDepth];
        ASSERT_LT(tx3_depth, 15);
        commitTx(/*accepted=*/0, /*budget_limited=*/false);
        EXPECT_EQ(ctrl[kDeviceGenerationControlDepthLastRecommendedDepth], tx3_depth);
        EXPECT_EQ(ctrl[kDeviceGenerationControlDepthEvaluatedWindows], 3);

        // Tx 4: Budget-limited non-terminal early stop still restores full envelope cap.
        (void)mtp2_after_draft_hop_device(0, 0.01f, ctrl.data());
        ASSERT_LT(ctrl[kDeviceGenerationControlCurrentDraftDepth], 15);
        commitTx(/*accepted=*/0, /*budget_limited=*/true);
    }

    /**
     * @test Replay regression for CPU calibrated `case 8/9` ledger and the
     *       Bellman-Dinkelbach serial-decode lower bound `lambda >= 1 / T(0)`:
     *       proves low-acceptance prose traces never collapse `lambda` below
     *       `1 / T(0)` or spiral into deep drafting (`d <= 2` on low-confidence
     *       hops), high-acceptance code traces rise cleanly above the floor and
     *       draft deep (`d >= 5`), and host MTPDepthController stays bit-exact
     *       with device SamplingMath across both CPU (`case 8`) and CUDA (`case 4`).
     */
    TEST(MTPDynamicPolicy2, SerialFloorPreventsLowAcceptanceDeepDraftSpiralHostDeviceBitExact)
    {
        // 1. Direct helper boundary tests.
        EXPECT_FLOAT_EQ(clampRenewalRateToSerialFloor(0.000010f, 37200.0f), mtp2DivRn(1.0f, 37200.0f));
        EXPECT_FLOAT_EQ(clampRenewalRateToSerialFloor(0.000035f, 37200.0f), 0.000035f);
        EXPECT_FLOAT_EQ(clampRenewalRateToSerialFloor(0.000010f, 0.0f), 0.000010f);

        // 2. Verify CPU calibrated case 8 (Greedy) and case 9 (Spec) ledgers & cuts.
        // CPU uses generic (unspecified) MTPDepthPolicyScope per MTPLearnedDepthPolicyContext::valid().
        const MTPDepthPolicyScope cpu_scope{};

        for (const auto mode : {MTPVerifyMode::Greedy, MTPVerifyMode::SpeculativeSampling})
        {
            const auto entry = resolveGeneratedMTPDynamicPolicy2Entry(
                MTPDepthPolicyBackend::CPU, MTPDepthPolicyModelClass::MoE, mode, cpu_scope);
            ASSERT_TRUE(entry.valid);
            ASSERT_TRUE(entry.ledger.valid());
            const float t0 = entry.ledger.transactionTimeUs(0u);
            EXPECT_NEAR(t0, 37200.0f, 1.0f);
            EXPECT_NEAR(entry.ledger.draft_hop_us, 13400.0f, 1.0f);
            EXPECT_GE(entry.initial_lambda_tok_per_us, mtp2DivRn(1.0f, t0) - 1e-9f);
            // At the serial floor 1/T(0), per-hop threshold tau_d sits cleanly in (0.40, 0.65)
            // so uncertain prose stops at d=1..2 while high-confidence code still drafts deep.
            const float floor_lam = mtp2DivRn(1.0f, t0);
            for (uint32_t d = 1u; d < kMaxDraftDepth; ++d)
            {
                const float tau = entry.cuts.thresholdAt(d, floor_lam);
                EXPECT_GT(tau, 0.40f) << "d=" << d;
                EXPECT_LT(tau, 0.65f) << "d=" << d;
            }
        }

        // 3. Replay adversarial low-acceptance prose followed by high-acceptance code on BOTH
        //    host MTPDepthController and device SamplingMath for CPU (case 8) and CUDA (case 4).
        for (const auto backend : {MTPDepthPolicyBackend::CPU, MTPDepthPolicyBackend::CUDA})
        {
            MTPDepthPolicyConfig cfg{};
            cfg.mode = MTPDepthPolicyMode::Dynamic;
            cfg.backend = backend;
            cfg.model_class = MTPDepthPolicyModelClass::MoE;
            cfg.min_depth = 1;
            cfg.max_depth = 15;
            cfg.initial_depth = 15;
            cfg.use_generated_policy = true;
            if (backend == MTPDepthPolicyBackend::CUDA)
            {
                cfg.scope.verifier_width_policy = MTPVerifierPhysicalWidthPolicy::DynamicDeviceEnvelope;
                cfg.scope.tp_width = 2;
                cfg.scope.pp_stages = 1;
                cfg.scope.retained_depth = 15;
                cfg.scope.hidden_dim = 2048;
                cfg.scope.main_layers = 40;
                cfg.scope.expert_count = 256;
                cfg.scope.experts_per_token = 8;
                cfg.scope.compute_capability_major = 8;
                cfg.scope.compute_capability_minor = 6;
            }

            MTPDepthController host_ctrl(cfg, /*configured_draft_tokens=*/15, MTPVerifyMode::Greedy);

            DeviceGenerationPolicy dev_policy;
            dev_policy.mode = DeviceGenerationPolicyMode::Dynamic;
            dev_policy.minimum_depth = 1;
            dev_policy.maximum_depth = 15;
            dev_policy.initial_depth = 15;
            dev_policy.enable_per_hop_stopping = true;
            dev_policy.learned = {
                .enabled = true,
                .backend = cfg.backend,
                .model_class = cfg.model_class,
                .verify_mode = MTPVerifyMode::Greedy,
                .scope = cfg.scope,
            };
            std::array<int, kDeviceGenerationControlCount> dev_ctrl{};
            ASSERT_TRUE(initialize_device_generation_control(
                /*max_new_tokens=*/256,
                /*response_capacity=*/256,
                dev_policy,
                dev_ctrl.data(),
                DeviceGenerationLeadingRowDisposition::PendingResponse,
                DeviceGenerationInitialization{}));

            const int entry_idx = selectGeneratedMTPDynamicPolicy2Index(
                cfg.backend, cfg.model_class, MTPVerifyMode::Greedy,
                cfg.scope.verifier_width_policy, cfg.scope.tp_width, cfg.scope.pp_stages);
            const float floor_lam = mtp2DivRn(1.0f, lookupGeneratedMTP2TransactionCostUs(entry_idx, 0u));

            EXPECT_EQ(floatToWord(host_ctrl.renewalRateTokPerUs()),
                      dev_ctrl[kDeviceGenerationControlMtp2LambdaBits]);
            EXPECT_GE(host_ctrl.renewalRateTokPerUs(), floor_lam);

            // Phase A: 24 zero-accept low-confidence prose transactions.
            // Without the serial floor, lambda collapses -> tau -> 0 -> spirals to d=10..15!
            for (int tx = 0; tx < 24; ++tx)
            {
                host_ctrl.beginDraftTransaction();
                int host_issued = 0;
                for (int slot = 0; slot < 15; ++slot)
                {
                    // Moderate-low margin (~0.6 -> q~0.29 -> PAV ~0.426)
                    const float q = mtpConfidenceFromLogitMargin(10.6f, 10.0f);
                    const bool hc = host_ctrl.afterDraftHop(slot, q);
                    const bool dc = mtp2_after_draft_hop_device(slot, q, dev_ctrl.data());
                    EXPECT_EQ(hc, dc) << "backend=" << static_cast<int>(backend) << " tx=" << tx << " slot=" << slot;
                    host_issued = slot + 1;
                    if (!hc)
                        break;
                }
                if (backend == MTPDepthPolicyBackend::CPU)
                    EXPECT_LE(host_issued, 2) << "CPU prose spiraled past d=2 on tx=" << tx;

                MTPPublicationWitness pub{};
                ASSERT_TRUE(MTPPublicationWitness::fromEmitted(1u, false, false, false, &pub));
                dev_ctrl[kDeviceGenerationControlLastTransactionEmittedTokenCount] = 1;
                ASSERT_TRUE(record_device_generation_depth_observation(0, false, false, dev_ctrl.data(), pub));
                MTPDepthObservation obs;
                obs.requested_depth = 15;
                obs.effective_depth = host_issued;
                obs.accepted_speculative_prefix = 0;
                obs.newly_emitted_tokens = 1u;
                obs.publication = pub;
                (void)host_ctrl.recordStep(obs);

                EXPECT_EQ(floatToWord(host_ctrl.renewalRateTokPerUs()),
                          dev_ctrl[kDeviceGenerationControlMtp2LambdaBits]);
                EXPECT_GE(host_ctrl.renewalRateTokPerUs(), floor_lam);
            }

            // Phase B: 20 high-confidence code transactions — still drafts deep and rises above floor.
            int code_depth_sum = 0;
            for (int tx = 0; tx < 20; ++tx)
            {
                host_ctrl.beginDraftTransaction();
                int host_issued = 0;
                for (int slot = 0; slot < 15; ++slot)
                {
                    const float q = mtpConfidenceFromLogitMargin(18.0f, 10.0f); // bin 15 -> p=0.938
                    const bool hc = host_ctrl.afterDraftHop(slot, q);
                    const bool dc = mtp2_after_draft_hop_device(slot, q, dev_ctrl.data());
                    EXPECT_EQ(hc, dc);
                    host_issued = slot + 1;
                    if (!hc)
                        break;
                }
                code_depth_sum += host_issued;
                const int accepted = host_issued;
                MTPPublicationWitness pub{};
                ASSERT_TRUE(MTPPublicationWitness::fromEmitted(
                    static_cast<uint32_t>(accepted + 1), false, false, false, &pub));
                dev_ctrl[kDeviceGenerationControlLastTransactionEmittedTokenCount] = accepted + 1;
                ASSERT_TRUE(record_device_generation_depth_observation(accepted, false, false, dev_ctrl.data(), pub));
                MTPDepthObservation obs;
                obs.requested_depth = 15;
                obs.effective_depth = host_issued;
                obs.accepted_speculative_prefix = accepted;
                obs.newly_emitted_tokens = static_cast<uint32_t>(accepted + 1);
                obs.publication = pub;
                (void)host_ctrl.recordStep(obs);

                EXPECT_EQ(floatToWord(host_ctrl.renewalRateTokPerUs()),
                          dev_ctrl[kDeviceGenerationControlMtp2LambdaBits]);
            }
            EXPECT_GE(code_depth_sum / 20, 5);
            EXPECT_GT(host_ctrl.renewalRateTokPerUs(), floor_lam);
        }
    }

    TEST(MTPDynamicPolicy2, Qwen435BROCmHidden2048ProfilesAndQFNPreservation)
    {
        // QFN (hidden_dim == 0 or 2560) must keep legacy ROCm indices (0, 1, 6, 7) untouched.
        EXPECT_EQ(selectGeneratedMTPDynamicPolicy2Index(
                      MTPDepthPolicyBackend::ROCm, MTPDepthPolicyModelClass::MoE,
                      MTPVerifyMode::Greedy, MTPVerifierPhysicalWidthPolicy::ExactLogicalRows, 4, 1, 0), 0);
        EXPECT_EQ(selectGeneratedMTPDynamicPolicy2Index(
                      MTPDepthPolicyBackend::ROCm, MTPDepthPolicyModelClass::MoE,
                      MTPVerifyMode::Greedy, MTPVerifierPhysicalWidthPolicy::ExactLogicalRows, 4, 1, 2560), 0);

        // Qwen4-35B-A3B (hidden_dim == 2048) selects dedicated strictly monotonic MI50 profiles (10..13).
        for (const int tp : {4, 1})
        {
            for (const auto mode : {MTPVerifyMode::Greedy, MTPVerifyMode::SpeculativeSampling})
            {
                MTPDepthPolicyScope scope{};
                scope.verifier_width_policy = MTPVerifierPhysicalWidthPolicy::ExactLogicalRows;
                scope.tp_width = tp;
                scope.pp_stages = 1;
                scope.hidden_dim = 2048;

                const int idx = selectGeneratedMTPDynamicPolicy2Index(
                    MTPDepthPolicyBackend::ROCm, MTPDepthPolicyModelClass::MoE, mode,
                    scope.verifier_width_policy, scope.tp_width, scope.pp_stages, scope.hidden_dim);
                const int expected_idx = (tp == 4)
                    ? (mode == MTPVerifyMode::Greedy ? 10 : 11)
                    : (mode == MTPVerifyMode::Greedy ? 12 : 13);
                EXPECT_EQ(idx, expected_idx);

                const auto entry = resolveGeneratedMTPDynamicPolicy2Entry(
                    MTPDepthPolicyBackend::ROCm, MTPDepthPolicyModelClass::MoE, mode, scope);
                ASSERT_TRUE(entry.valid);
                ASSERT_TRUE(entry.ledger.has_exact_rows);
                const int expected_init = (tp == 4) ? 4 : 3;
                EXPECT_EQ(entry.initial_depth, expected_init);
                EXPECT_EQ(lookupGeneratedMTP2InitialDepth(idx), expected_init);

                // Strictly monotonic T(d) across d = 0..15 and exact Track 104 c8/c7 > 9/8 dominance.
                for (uint32_t d = 1u; d <= 15u; ++d)
                {
                    const float prev = entry.ledger.transactionTimeUs(d - 1u);
                    const float curr = entry.ledger.transactionTimeUs(d);
                    EXPECT_GT(curr, prev) << "tp=" << tp << " d=" << d;
                    EXPECT_FLOAT_EQ(lookupGeneratedMTP2TransactionCostUs(idx, d), curr);
                }
                const double c7 = static_cast<double>(entry.ledger.transactionTimeUs(7u));
                const double c8 = static_cast<double>(entry.ledger.transactionTimeUs(8u));
                EXPECT_GT(c8 / c7, 9.0 / 8.0);
            }
        }
    }

    /**
     * @test Qwen4-35B-A3B (`hidden_dim == 2048`) CPU exact-row profiles (14/15),
     *       legacy QFN/unscoped CPU preservation (8/9), and host/device Regime B
     *       parity across both per-hop neural stopping and prompt-suffix bypass.
     */
    TEST(MTPDynamicPolicy2, Qwen435BCPUHidden2048ExactRowsAndPromptSuffixBypassParity)
    {
        // Legacy QFN (hidden_dim == 2560) and unscoped CPU (hidden_dim == 0) stay on case 8/9.
        for (const int h : {0, 2560})
        {
            EXPECT_EQ(selectGeneratedMTPDynamicPolicy2Index(
                          MTPDepthPolicyBackend::CPU, MTPDepthPolicyModelClass::MoE,
                          MTPVerifyMode::Greedy, MTPVerifierPhysicalWidthPolicy::BoundedLogicalBucket, 2, 1, h), 8);
            EXPECT_EQ(selectGeneratedMTPDynamicPolicy2Index(
                          MTPDepthPolicyBackend::CPU, MTPDepthPolicyModelClass::MoE,
                          MTPVerifyMode::SpeculativeSampling, MTPVerifierPhysicalWidthPolicy::BoundedLogicalBucket, 2, 1, h), 9);
        }

        // Qwen4-35B-A3B (hidden_dim == 2048) selects exact-row CPU profiles 14 (Greedy) / 15 (Spec).
        for (const auto mode : {MTPVerifyMode::Greedy, MTPVerifyMode::SpeculativeSampling})
        {
            MTPDepthPolicyScope scope{};
            scope.verifier_width_policy = MTPVerifierPhysicalWidthPolicy::BoundedLogicalBucket;
            scope.tp_width = 2;
            scope.pp_stages = 1;
            scope.retained_depth = 15;
            scope.hidden_dim = 2048;
            scope.main_layers = 40;
            scope.expert_count = 256;
            scope.experts_per_token = 8;
            scope.compute_capability_major = 1;
            scope.compute_capability_minor = 0;
            ASSERT_TRUE(scope.valid());

            const int expected_idx = (mode == MTPVerifyMode::Greedy) ? 14 : 15;
            const int idx = selectGeneratedMTPDynamicPolicy2Index(
                MTPDepthPolicyBackend::CPU, MTPDepthPolicyModelClass::MoE, mode,
                scope.verifier_width_policy, scope.tp_width, scope.pp_stages, scope.hidden_dim);
            EXPECT_EQ(idx, expected_idx);

            const auto entry = resolveGeneratedMTPDynamicPolicy2Entry(
                MTPDepthPolicyBackend::CPU, MTPDepthPolicyModelClass::MoE, mode, scope);
            ASSERT_TRUE(entry.valid);
            ASSERT_TRUE(entry.ledger.has_exact_rows);
            EXPECT_FLOAT_EQ(entry.ledger.draft_hop_us, 1282.0f);
            const int expected_init_depth = (mode == MTPVerifyMode::Greedy) ? 2 : 3;
            EXPECT_EQ(entry.initial_depth, expected_init_depth);
            EXPECT_EQ(lookupGeneratedMTP2InitialDepth(idx), expected_init_depth);
            EXPECT_TRUE(entry.pav.monotoneValid());
            for (uint32_t d = 1u; d <= 15u; ++d)
            {
                const float prev = entry.ledger.transactionTimeUs(d - 1u);
                const float curr = entry.ledger.transactionTimeUs(d);
                EXPECT_GT(curr, prev) << "d=" << d;
                EXPECT_FLOAT_EQ(lookupGeneratedMTP2TransactionCostUs(idx, d), curr);
            }
            for (uint32_t d = 1u; d < kMaxDraftDepth; ++d)
            {
                EXPECT_FLOAT_EQ(lookupGeneratedMTP2Cut(idx, d), entry.cuts.cutAt(d));
                EXPECT_GT(entry.cuts.cutAt(d), 0.0f);
            }
        }

        // Verify host MTPDepthController stays in Regime B (max_depth == 15) and matches
        // SamplingMath bit-for-bit across interleaved per-hop neural + prompt-suffix bypass txs!
        MTPDepthPolicyConfig cfg{};
        cfg.mode = MTPDepthPolicyMode::Dynamic;
        cfg.backend = MTPDepthPolicyBackend::CPU;
        cfg.model_class = MTPDepthPolicyModelClass::MoE;
        cfg.min_depth = 1;
        cfg.max_depth = 15;
        cfg.initial_depth = 15;
        cfg.use_generated_policy = true;
        cfg.scope = {
            .verifier_width_policy = MTPVerifierPhysicalWidthPolicy::BoundedLogicalBucket,
            .tp_width = 2,
            .pp_stages = 1,
            .retained_depth = 15,
            .hidden_dim = 2048,
            .main_layers = 40,
            .expert_count = 256,
            .experts_per_token = 8,
            .compute_capability_major = 1,
            .compute_capability_minor = 0,
        };
        MTPDepthController host_ctrl(cfg, /*configured_draft_tokens=*/15, MTPVerifyMode::Greedy);

        DeviceGenerationPolicy dev_policy{};
        dev_policy.mode = DeviceGenerationPolicyMode::Dynamic;
        dev_policy.minimum_depth = 1;
        dev_policy.maximum_depth = 15;
        dev_policy.initial_depth = 15;
        dev_policy.enable_per_hop_stopping = true;
        dev_policy.learned = {
            .enabled = true,
            .backend = cfg.backend,
            .model_class = cfg.model_class,
            .verify_mode = MTPVerifyMode::Greedy,
            .scope = cfg.scope,
        };
        ASSERT_TRUE(dev_policy.valid());
        std::array<int, kDeviceGenerationControlCount> dev_ctrl{};
        ASSERT_TRUE(initialize_device_generation_control(
            256, 256, dev_policy, dev_ctrl.data(),
            DeviceGenerationLeadingRowDisposition::PendingResponse,
            DeviceGenerationInitialization{}));
        EXPECT_EQ(floatToWord(host_ctrl.renewalRateTokPerUs()),
                  dev_ctrl[kDeviceGenerationControlMtp2LambdaBits]);

        // Tx 0: Low-confidence prose -> stops early at d=1..2.
        host_ctrl.beginDraftTransaction();
        int tx0_d = 0;
        for (int slot = 0; slot < 15; ++slot)
        {
            const float q = mtpConfidenceFromLogitMargin(10.2f, 10.0f);
            const bool hc = host_ctrl.afterDraftHop(slot, q);
            const bool dc = mtp2_after_draft_hop_device(slot, q, dev_ctrl.data());
            EXPECT_EQ(hc, dc);
            tx0_d = slot + 1;
            if (!hc) break;
        }
        EXPECT_LE(tx0_d, 2);
        {
            MTPPublicationWitness pub{};
            ASSERT_TRUE(MTPPublicationWitness::fromEmitted(1u, false, false, false, &pub));
            dev_ctrl[kDeviceGenerationControlLastTransactionEmittedTokenCount] = 1;
            ASSERT_TRUE(record_device_generation_depth_observation(0, false, false, dev_ctrl.data(), pub));
            (void)host_ctrl.recordStep({15, tx0_d, 0, false, false, 1u, pub});
            EXPECT_EQ(host_ctrl.currentDepth(), 15);
            EXPECT_EQ(floatToWord(host_ctrl.renewalRateTokPerUs()),
                      dev_ctrl[kDeviceGenerationControlMtp2LambdaBits]);
        }

        // Tx 1: Prompt-suffix bypass (beginDraftTransaction called, 0 neural hops -> burst_len = 8).
        // Host controller MUST remain in Regime B (currentDepth == 15) and update lambda cleanly!
        host_ctrl.beginDraftTransaction();
        {
            MTPPublicationWitness pub{};
            ASSERT_TRUE(MTPPublicationWitness::fromEmitted(9u, false, false, false, &pub));
            const auto dec = host_ctrl.recordStep({15, 8, 8, false, false, 9u, pub});
            EXPECT_EQ(dec.recommended_depth, 8);
            EXPECT_EQ(host_ctrl.currentDepth(), 15);
        }

        // Tx 2: High-confidence code -> drafts deep (>= 7) after prompt-suffix bypass!
        host_ctrl.beginDraftTransaction();
        int tx2_d = 0;
        for (int slot = 0; slot < 15; ++slot)
        {
            const float q = mtpConfidenceFromLogitMargin(18.0f, 10.0f); // bin 15 -> 0.977
            const bool hc = host_ctrl.afterDraftHop(slot, q);
            tx2_d = slot + 1;
            if (!hc) break;
        }
        EXPECT_GE(tx2_d, 7);
    }
} // namespace llaminar2::test
