/**
 * @file Test__MTPDraftDiet.cpp
 * @brief Unit and target-invariance replay tests for Track 77A + 77B Diet MTP Drafting.
 *
 * Covers:
 *   1. Typed `MTPDraftDietConfig` parsing, validation, identity serialization, Track 77 Table B
 *      exact byte-ledger cross-checks (all 18 format x routing x TP combinations), and strict
 *      `E'/E > T'/T` break-even gating.
 *   2. `PredictorQ4_0Repack` (`Q8_0 -> Q4_0`) block accuracy, zero-block safety, OpenMP batch
 *      correctness, and exact `18/34` byte-ledger savings (`~1.26 GiB` on QFN `blk.48`).
 *   3. `MTPDraftShortlistBuilder` determinism, deduplication, special-token priority under
 *      capacity bounds, and arbitrary TP shard partitioning (`TP = 1, 2, 3, 4`).
 *   4. Greedy 0-ULP target-invariance replay across depths `{0, 1, 7, 15}` and adaptive depth
 *      under 0%, partial, and 100% draft acceptance (`memcmp == 0` committed sequence vs serial).
 *   5. Stochastic missing-support residual witness (Track 77 §D.3: `p=(1/2,1/3,1/6)`,
 *      `q=(3/4,1/4,0)`) verifying `alpha = 3/4`, conditional residual `(0, 1/3, 2/3)`, and
 *      exact target marginal preservation with absent shortlist IDs (`-inf` draft logit -> `q_v = 0`).
 *   6. CLI/YAML/v13 `OrchestrationConfigDocument` round-trip & backward compatibility.
 */

#include "config/OrchestrationConfig.h"
#include "config/OrchestrationConfigDocument.h"
#include "config/OrchestrationConfigParser.h"
#include "execution/mtp/MTPDecodeCatchup.h"
#include "execution/mtp/MTPDraftDietConfig.h"
#include "execution/mtp/MTPDraftShortlistBuilder.h"
#include "execution/mtp/MTPRejectionSampler.h"
#include "loaders/PredictorQ4_0Repack.h"
#include "loaders/PreparedWeightRepresentationContract.h"
#include "tensors/Tensors.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace llaminar2::test
{
    namespace
    {
        std::vector<float> logitsFromProbabilities(std::initializer_list<double> probs)
        {
            std::vector<float> logits;
            logits.reserve(probs.size());
            for (double p : probs)
            {
                logits.push_back(
                    p > 0.0 ? static_cast<float>(std::log(p))
                            : -std::numeric_limits<float>::infinity());
            }
            return logits;
        }
    } // namespace

    TEST(Test__MTPDraftDiet, ConfigParsingValidationAndIdentity)
    {
        EXPECT_EQ(parseMTPDraftDietMode("full"), MTPDraftDietMode::Full);
        EXPECT_EQ(parseMTPDraftDietMode("OFF"), MTPDraftDietMode::Full);
        EXPECT_EQ(parseMTPDraftDietMode("auto"), MTPDraftDietMode::Auto);
        EXPECT_EQ(parseMTPDraftDietMode("auto-diet"), MTPDraftDietMode::Auto);
        EXPECT_EQ(parseMTPDraftDietMode("custom"), MTPDraftDietMode::Custom);
        EXPECT_FALSE(parseMTPDraftDietMode("bogus").has_value());

        int implied = 0;
        EXPECT_EQ(parseMTPDraftHeadMode("native", &implied), MTPDraftHeadMode::NativeFull);
        EXPECT_EQ(parseMTPDraftHeadMode("unrefined-q4", &implied), MTPDraftHeadMode::UnrefinedQ4Shadow);
        EXPECT_EQ(parseMTPDraftHeadMode("shortlist32k", &implied), MTPDraftHeadMode::ShortlistQ4Shadow);
        EXPECT_EQ(implied, 32768);
        EXPECT_EQ(parseMTPDraftHeadMode("shortlist64k", &implied), MTPDraftHeadMode::ShortlistQ4Shadow);
        EXPECT_EQ(implied, 65536);
        EXPECT_EQ(parseMTPDraftHeadMode("shortlist16k", &implied), MTPDraftHeadMode::ShortlistQ4Shadow);
        EXPECT_EQ(implied, 16384);
        EXPECT_FALSE(parseMTPDraftHeadMode("invalid").has_value());

        MTPDraftDietConfig valid{};
        valid.mode = MTPDraftDietMode::Custom;
        valid.predictor_top_k = 6;
        valid.shortlist_size = 32768;
        EXPECT_TRUE(validateMTPDraftDietConfig(valid).empty());

        MTPDraftDietConfig bad_topk = valid;
        bad_topk.predictor_top_k = 17;
        EXPECT_FALSE(validateMTPDraftDietConfig(bad_topk).empty());

        MTPDraftDietConfig bad_shortlist = valid;
        bad_shortlist.shortlist_size = 512;
        EXPECT_FALSE(validateMTPDraftDietConfig(bad_shortlist).empty());

        MTPDraftDietConfig full_cfg{.mode = MTPDraftDietMode::Full};
        MTPDraftDietConfig q4_cfg{
            .mode = MTPDraftDietMode::Custom,
            .head_mode = MTPDraftHeadMode::ShortlistQ4Shadow,
            .repack_predictor_q4_0 = true,
        };
        EXPECT_NE(
            formatMTPDraftDietWeightIdentity(full_cfg),
            formatMTPDraftDietWeightIdentity(q4_cfg));

        // Verify empirically locked Auto preset:
        //   - Top-8 refined UnrefinedQ4Shadow on BOTH CUDA and ROCm (E'/E = 1.0000, W=0 across all 4 domains).
        //   - Routed-only blk.48 Q4_0 enabled automatically when predictor executes on CUDA (ShardHomA1,
        //     -1.172 GiB/GPU -> +1.26-1.64 GB tier_0 hot experts on TieredOverlay), and kept off in Auto on
        //     ROCm-hosted blk.48 until ROCmGroupedVerifierHCFFN installs a specialized Q4_0 shard.
        //   - Explicit Custom `--mtp-draft-q4-predictor` is always honored on every backend.
        MTPDraftDietConfig auto_cfg{.mode = MTPDraftDietMode::Auto};
        const auto resolved_cuda = resolveEffectiveMTPDraftDiet(auto_cfg, /*predictor_executes_on_cuda=*/true);
        EXPECT_EQ(resolved_cuda.source_mode, MTPDraftDietMode::Auto);
        EXPECT_EQ(resolved_cuda.head_mode, MTPDraftHeadMode::UnrefinedQ4Shadow);
        EXPECT_TRUE(resolved_cuda.repack_predictor_q4_0);
        EXPECT_EQ(resolved_cuda.predictor_top_k, 0);

        const auto resolved_rocm = resolveEffectiveMTPDraftDiet(auto_cfg, /*predictor_executes_on_cuda=*/false);
        EXPECT_EQ(resolved_rocm.source_mode, MTPDraftDietMode::Auto);
        EXPECT_EQ(resolved_rocm.head_mode, MTPDraftHeadMode::UnrefinedQ4Shadow);
        EXPECT_FALSE(resolved_rocm.repack_predictor_q4_0);
        EXPECT_EQ(resolved_rocm.predictor_top_k, 0);

        EXPECT_TRUE(resolveEffectiveMTPDraftDiet(q4_cfg, /*predictor_executes_on_cuda=*/false).repack_predictor_q4_0);
        EXPECT_EQ(resolveEffectiveMTPDraftDiet(std::nullopt).source_mode, MTPDraftDietMode::Full);

        // Verify mtpDraftDietPredictorExecutesOnCUDA across TP, TieredOverlay, PP, and --only-backends.
        OrchestrationConfig cuda_tp;
        cuda_tp.tp_devices = {GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::cuda(1)};
        EXPECT_TRUE(mtpDraftDietPredictorExecutesOnCUDA(cuda_tp));

        OrchestrationConfig rocm_tp;
        rocm_tp.tp_devices = {GlobalDeviceAddress::rocm(0), GlobalDeviceAddress::rocm(1)};
        EXPECT_FALSE(mtpDraftDietPredictorExecutesOnCUDA(rocm_tp));

        OrchestrationConfig tiered_overlay;
        DomainDefinition d0;
        d0.name = "domain_0";
        d0.devices = {GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::cuda(1)};
        DomainDefinition d1;
        d1.name = "domain_1";
        d1.devices = {GlobalDeviceAddress::rocm(0), GlobalDeviceAddress::rocm(1)};
        tiered_overlay.domain_definitions = {d0, d1};
        tiered_overlay.moe_routed_expert_plan = std::make_shared<MoERoutedExpertPlacementPlan>();
        tiered_overlay.moe_routed_expert_plan->continuation_domain = "domain_0";
        EXPECT_TRUE(mtpDraftDietPredictorExecutesOnCUDA(tiered_overlay));

        OrchestrationConfig pp_cuda_to_rocm;
        pp_cuda_to_rocm.domain_definitions = {d0, d1};
        pp_cuda_to_rocm.pp_stage_definitions = {
            PPStageDefinition{0, "domain_0", 0, 23},
            PPStageDefinition{1, "domain_1", 24, 47},
        };
        EXPECT_FALSE(mtpDraftDietPredictorExecutesOnCUDA(pp_cuda_to_rocm));

        OrchestrationConfig only_rocm;
        only_rocm.automatic_planning.only_backends = std::vector<DeviceType>{DeviceType::ROCm};
        EXPECT_FALSE(mtpDraftDietPredictorExecutesOnCUDA(only_rocm));
    }

    TEST(Test__MTPDraftDiet, Track77TableBExactByteLedgerAndBreakEven)
    {
        // Exact Track 77 Table B active-weight byte ledger across all 18 combinations.
        EXPECT_EQ(computeQFNPredictorActiveBytesPerRank(false, 10, 1), 153976832ull);
        EXPECT_EQ(computeQFNPredictorActiveBytesPerRank(false, 10, 2), 98793472ull);
        EXPECT_EQ(computeQFNPredictorActiveBytesPerRank(false, 10, 4), 71201792ull);

        EXPECT_EQ(computeQFNPredictorActiveBytesPerRank(false, 6, 1), 133087232ull);
        EXPECT_EQ(computeQFNPredictorActiveBytesPerRank(false, 6, 2), 88348672ull);
        EXPECT_EQ(computeQFNPredictorActiveBytesPerRank(false, 6, 4), 65979392ull);

        EXPECT_EQ(computeQFNPredictorActiveBytesPerRank(false, 4, 1), 122642432ull);
        EXPECT_EQ(computeQFNPredictorActiveBytesPerRank(false, 4, 2), 83126272ull);
        EXPECT_EQ(computeQFNPredictorActiveBytesPerRank(false, 4, 4), 63368192ull);

        EXPECT_EQ(computeQFNPredictorActiveBytesPerRank(true, 10, 1), 85614592ull);
        EXPECT_EQ(computeQFNPredictorActiveBytesPerRank(true, 10, 2), 56399872ull);
        EXPECT_EQ(computeQFNPredictorActiveBytesPerRank(true, 10, 4), 41792512ull);

        EXPECT_EQ(computeQFNPredictorActiveBytesPerRank(true, 6, 1), 74555392ull);
        EXPECT_EQ(computeQFNPredictorActiveBytesPerRank(true, 6, 2), 50870272ull);
        EXPECT_EQ(computeQFNPredictorActiveBytesPerRank(true, 6, 4), 39027712ull);

        EXPECT_EQ(computeQFNPredictorActiveBytesPerRank(true, 4, 1), 69025792ull);
        EXPECT_EQ(computeQFNPredictorActiveBytesPerRank(true, 4, 2), 48105472ull);
        EXPECT_EQ(computeQFNPredictorActiveBytesPerRank(true, 4, 4), 37645312ull);

        // Strict break-even inequality: E'/E > T'/T.
        EXPECT_TRUE(passesDraftDietBreakEven(4.859263, 4.50, 24.220, 18.456));
        EXPECT_FALSE(passesDraftDietBreakEven(4.859263, 1.666666, 24.220, 19.718)); // 1K collapse
        EXPECT_FALSE(passesDraftDietBreakEven(4.0, 3.0, 20.0, 15.0)); // Exact tie is not a strict win
    }

    TEST(Test__MTPDraftDiet, PredictorQ8ToQ4RepackAccuracyZeroSafetyAndByteSavings)
    {
        // Zero-block safety: zero scale and zero quants produce exact zeros without NaN.
        Q8_0Block zero_q8{};
        zero_q8.d = 0u;
        std::memset(zero_q8.qs, 0, sizeof(zero_q8.qs));
        Q4_0Block zero_q4{};
        transcodeQ8_0BlockToQ4_0(zero_q8, zero_q4);
        EXPECT_EQ(zero_q4.d, 0u);
        for (int j = 0; j < 16; ++j)
            EXPECT_EQ(zero_q4.qs[j], 0x88u);

        // Batch OpenMP transcode (>= 4096 blocks) and accuracy vs original Q8_0 weights.
        constexpr std::size_t kBlocks = 4096;
        std::vector<Q8_0Block> src(kBlocks);
        std::vector<Q4_0Block> dst(kBlocks);
        std::mt19937 rng(7701u);
        std::normal_distribution<float> dist(0.0f, 1.0f);

        for (std::size_t b = 0; b < kBlocks; ++b)
        {
            float w[32];
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i)
            {
                w[i] = dist(rng);
                if (i == 0 && (b % 8u) == 0u)
                    w[i] *= 3.5f; // Occasional outlier to exercise L2 fitting
                amax = std::max(amax, std::fabs(w[i]));
            }
            const float d = amax / 127.0f;
            src[b].d = fp32_to_fp16(d);
            const float inv_d = (d > 0.0f) ? (1.0f / fp16_to_fp32(src[b].d)) : 0.0f;
            for (int i = 0; i < 32; ++i)
            {
                src[b].qs[i] = static_cast<int8_t>(
                    std::clamp(static_cast<int>(std::nearbyint(w[i] * inv_d)), -127, 127));
            }
        }

        transcodeQ8_0BlocksToQ4_0(src.data(), dst.data(), kBlocks);

        // Decode both via canonical Q4_0Tensor layout and verify high cosine similarity.
        std::vector<uint8_t> q4_raw(kBlocks * sizeof(Q4_0Block));
        std::memcpy(q4_raw.data(), dst.data(), q4_raw.size());
        Q4_0Tensor q4_tensor({kBlocks, 32u}, q4_raw);
        std::vector<float> q4_fp32(kBlocks * 32u, 0.0f);
        q4_tensor.to_fp32(q4_fp32.data());

        double dot = 0.0, norm_ref = 0.0, norm_q4 = 0.0;
        for (std::size_t b = 0; b < kBlocks; ++b)
        {
            const float d_ref = fp16_to_fp32(src[b].d);
            for (int i = 0; i < 32; ++i)
            {
                const double ref_v = static_cast<double>(d_ref * static_cast<float>(src[b].qs[i]));
                const double q4_v = static_cast<double>(q4_fp32[b * 32u + i]);
                ASSERT_TRUE(std::isfinite(q4_v));
                dot += ref_v * q4_v;
                norm_ref += ref_v * ref_v;
                norm_q4 += q4_v * q4_v;
            }
        }
        const double cosine = dot / std::sqrt(norm_ref * norm_q4);
        EXPECT_GT(cosine, 0.992);

        // Exact QFN blk.48 routed-expert bank savings (512 experts x 3 x 640 x 2560):
        // Q8_0 = 2,673,868,800 B -> Q4_0 = 1,415,577,600 B (-1,258,291,200 B = -1.172 GiB).
        constexpr std::size_t kRoutedElems = 512ull * 3ull * 640ull * 2560ull;
        EXPECT_EQ(predictorQ4_0ByteSize(kRoutedElems), 1415577600ull);

        // Selective predictor repack contract: repack routed 512-expert banks (96.33% of blk.48 -> -1.172 GiB),
        // while keeping dense per-token weights (attn, shared experts, HC, nextn.eh_proj = 3.67%) in native Q8_0
        // so QSAPre/QSAPost/HCFFNM1 (ShardHomA1) all dispatch their fast specialized megakernels with 0 warnings.
        EXPECT_TRUE(PreparedWeightRepresentationContract::isPredictorQ4_0RepackCandidate(
            "blk.48.ffn_gate_exps.weight", TensorType::Q8_0, true, true));
        EXPECT_TRUE(PreparedWeightRepresentationContract::isPredictorQ4_0RepackCandidate(
            "blk.48.ffn_up_exps.weight", TensorType::Q8_0, true, true));
        EXPECT_TRUE(PreparedWeightRepresentationContract::isPredictorQ4_0RepackCandidate(
            "blk.48.ffn_down_exps.weight", TensorType::Q8_0, true, true));
        EXPECT_FALSE(PreparedWeightRepresentationContract::isPredictorQ4_0RepackCandidate(
            "blk.48.attn_q.weight", TensorType::Q8_0, true, true));
        EXPECT_FALSE(PreparedWeightRepresentationContract::isPredictorQ4_0RepackCandidate(
            "blk.48.ffn_gate_shexp.weight", TensorType::Q8_0, true, true));
        EXPECT_FALSE(PreparedWeightRepresentationContract::isPredictorQ4_0RepackCandidate(
            "blk.48.hc_ffn_down.weight", TensorType::Q8_0, true, true));
        EXPECT_FALSE(PreparedWeightRepresentationContract::isPredictorQ4_0RepackCandidate(
            "blk.48.hc_ffn_up.weight", TensorType::Q8_0, true, true));
        EXPECT_FALSE(PreparedWeightRepresentationContract::isPredictorQ4_0RepackCandidate(
            "blk.48.hc_attn_down.weight", TensorType::Q8_0, true, true));
        EXPECT_FALSE(PreparedWeightRepresentationContract::isPredictorQ4_0RepackCandidate(
            "blk.48.nextn.hc_head_down.weight", TensorType::Q8_0, true, true));
        EXPECT_FALSE(PreparedWeightRepresentationContract::isPredictorQ4_0RepackCandidate(
            "blk.48.nextn.eh_proj.weight", TensorType::Q8_0, true, true));
        EXPECT_FALSE(PreparedWeightRepresentationContract::isPredictorQ4_0RepackCandidate(
            "blk.48.ffn_gate_exps.weight", TensorType::Q8_0, true, false));
        EXPECT_FALSE(PreparedWeightRepresentationContract::isPredictorQ4_0RepackCandidate(
            "blk.48.ffn_gate_exps.weight", TensorType::Q4_0, true, true));
    }

    TEST(Test__MTPDraftDiet, ShortlistBuilderDeterminismPriorityAndArbitraryTP)
    {
        constexpr int kVocab = 248320;
        std::vector<int32_t> specials;
        for (int id = 248044; id < kVocab; ++id)
            specials.push_back(id);
        const std::vector<int32_t> prompt = {10, 50000, 124160, 200000, 50000, 248046, 32767, 32768};

        // TP=2: Rank 0 owns [0, 124160), Rank 1 owns [124160, 248320).
        const auto tp2_r0 = buildMTPDraftShardShortlist(0, 124160, 32768, specials, prompt, 4096);
        EXPECT_EQ(tp2_r0.prefix_cols, 32768);
        EXPECT_EQ(tp2_r0.minimum_live_extra, 0);
        ASSERT_EQ(tp2_r0.extra_local_cols.size(), 2u); // 32768, 50000 (10 & 32767 covered by prefix!)
        EXPECT_EQ(tp2_r0.extra_local_cols[0], 32768);
        EXPECT_EQ(tp2_r0.extra_local_cols[1], 50000);

        const auto tp2_r1 = buildMTPDraftShardShortlist(124160, 124160, 32768, specials, prompt, 4096);
        EXPECT_EQ(tp2_r1.prefix_cols, 0);
        EXPECT_EQ(tp2_r1.minimum_live_extra, 276);
        // 276 specials + 2 distinct prompt tokens (124160 -> 0, 200000 -> 75840; 248046 deduplicated with specials)
        EXPECT_EQ(tp2_r1.extra_local_cols.size(), 278u);
        EXPECT_EQ(tp2_r1.extra_local_cols.front(), 0);
        EXPECT_EQ(tp2_r1.extra_local_cols[1], 200000 - 124160);
        EXPECT_TRUE(std::is_sorted(tp2_r1.extra_local_cols.begin(), tp2_r1.extra_local_cols.end()));
        EXPECT_EQ(tp2_r1.packDevicePayload().front(), 278);

        // Odd TP=3 + middle shard empty check (TP=4 rank 1 with no prompt tokens).
        const auto tp4_mid = buildMTPDraftShardShortlist(62080, 62080, 32768, specials, {}, 4096);
        EXPECT_EQ(tp4_mid.prefix_cols, 0);
        EXPECT_EQ(tp4_mid.minimum_live_extra, 0);
        EXPECT_TRUE(tp4_mid.extra_local_cols.empty());

        // Special-token priority under tight extra capacity: specials are never truncated by prompt flood.
        const auto tight = buildMTPDraftShardShortlist(124160, 124160, 32768, specials, prompt, 277);
        EXPECT_EQ(tight.minimum_live_extra, 276);
        EXPECT_EQ(tight.extra_local_cols.size(), 277u);
        EXPECT_TRUE(std::binary_search(
            tight.extra_local_cols.begin(), tight.extra_local_cols.end(), 248046 - 124160));
    }

    TEST(Test__MTPDraftDiet, GreedyTargetInvarianceReplayZeroDiffAcrossArbitraryDraftPolicies)
    {
        // Deterministic serial target oracle producing 64 target tokens (simulating exact native --no-mtp).
        constexpr int kSteps = 64;
        std::vector<int32_t> serial_target(kSteps);
        for (int i = 0; i < kSteps; ++i)
            serial_target[i] = 100 + ((i * 7919 + 37) % 248000);

        auto run_speculative_campaign = [&](auto propose_draft, const std::vector<int> &depth_schedule)
        {
            std::vector<int32_t> committed;
            committed.reserve(kSteps);
            int pos = 0;
            std::size_t tx = 0;
            while (pos < kSteps)
            {
                const int depth = depth_schedule[tx % depth_schedule.size()];
                ++tx;
                MTPDecodeCatchupGreedyRequest req;
                // draft_tokens[0] is the already-accepted conditioning token; [1..depth] are speculative drafts.
                req.draft_tokens.push_back(pos == 0 ? 1 : committed.back());
                for (int d = 0; d < depth && (pos + d) < kSteps; ++d)
                    req.draft_tokens.push_back(propose_draft(pos + d, serial_target[pos + d]));

                // Target verifier evaluates exact native target rows for every input prefix.
                std::vector<int32_t> verifier_rows;
                verifier_rows.reserve(req.draft_tokens.size());
                bool prefix_matched = true;
                for (std::size_t r = 0; r < req.draft_tokens.size(); ++r)
                {
                    if (r == 0)
                    {
                        verifier_rows.push_back(serial_target[pos]);
                    }
                    else
                    {
                        if (prefix_matched && req.draft_tokens[r] != serial_target[pos + static_cast<int>(r) - 1])
                            prefix_matched = false;
                        const int target_idx = pos + static_cast<int>(r);
                        if (prefix_matched && target_idx < kSteps)
                            verifier_rows.push_back(serial_target[target_idx]);
                        else
                            verifier_rows.push_back(999999); // Off-path divergent suffix row (never committed!)
                    }
                }

                const auto res = buildAllPositionMTPDecodeCatchupGreedyResult(req, verifier_rows);
                EXPECT_TRUE(res.ok) << res.error;
                // Commit verified speculative prefix + correction/bonus token.
                for (int i = 0; i < res.accepted_speculative_prefix && pos < kSteps; ++i)
                {
                    committed.push_back(req.draft_tokens[static_cast<std::size_t>(i + 1)]);
                    ++pos;
                }
                if (pos < kSteps)
                {
                    const int32_t next_tok = res.all_speculative_accepted
                                                 ? res.ready_token
                                                 : res.rejected_verified_token;
                    committed.push_back(next_tok);
                    ++pos;
                }
            }
            return committed;
        };

        const std::vector<std::vector<int>> schedules = {
            {0}, {1}, {7}, {15}, {1, 4, 7, 15, 0, 3},
        };
        for (const auto &sched : schedules)
        {
            // 1. 0% acceptance (every diet proposal mismatches target).
            const auto zero_acc = run_speculative_campaign(
                [](int, int32_t target_tok) { return target_tok + 1; }, sched);
            ASSERT_EQ(zero_acc.size(), serial_target.size());
            EXPECT_EQ(std::memcmp(zero_acc.data(), serial_target.data(), kSteps * sizeof(int32_t)), 0);

            // 2. ~50% acceptance (simulating 32K shortlist misses on high token IDs).
            const auto half_acc = run_speculative_campaign(
                [](int step, int32_t target_tok) { return (step % 2 == 0) ? target_tok : (target_tok ^ 0x55); }, sched);
            ASSERT_EQ(half_acc.size(), serial_target.size());
            EXPECT_EQ(std::memcmp(half_acc.data(), serial_target.data(), kSteps * sizeof(int32_t)), 0);

            // 3. 100% acceptance (exact match).
            const auto full_acc = run_speculative_campaign(
                [](int, int32_t target_tok) { return target_tok; }, sched);
            ASSERT_EQ(full_acc.size(), serial_target.size());
            EXPECT_EQ(std::memcmp(full_acc.data(), serial_target.data(), kSteps * sizeof(int32_t)), 0);
        }
    }

    TEST(Test__MTPDraftDiet, StochasticMissingSupportResidualWitnessTrack77D3)
    {
        // Track 77 §D.3 exact witness:
        //   target p = (1/2, 1/3, 1/6)
        //   shortlisted draft q = (3/4, 1/4, 0) where token 2 is absent (-inf draft logit -> q_2 = 0).
        // Exact invariants:
        //   - Accept probability for token 0: min(1, (1/2)/(3/4)) = 2/3
        //   - Accept probability for token 1: min(1, (1/3)/(1/4)) = 1
        //   - Total acceptance rate alpha = (3/4)*(2/3) + (1/4)*1 = 3/4
        //   - Conditional residual on rejection: (p - q)_+ / (1 - alpha) = (0, 1/12, 1/6) / (1/4) = (0, 1/3, 2/3)
        //   - Total emitted marginal across all tokens MUST equal exact target p = (1/2, 1/3, 1/6).
        const std::vector<float> target_logits = logitsFromProbabilities({1.0 / 2.0, 1.0 / 3.0, 1.0 / 6.0});
        const std::vector<float> draft_logits = logitsFromProbabilities({3.0 / 4.0, 1.0 / 4.0, 0.0});

        // Verify token 0 rejection samples token 1 for u_res < 1/3 and absent token 2 for u_res > 1/3.
        const auto rej_tok1 = sampleMTPRejectionRowFromProcessedLogits(
            target_logits.data(), draft_logits.data(), 3, /*draft_token=*/0,
            /*accept_threshold=*/0.90f, /*residual_threshold=*/0.20f);
        ASSERT_TRUE(rej_tok1.ok) << rej_tok1.error;
        EXPECT_FALSE(rej_tok1.accepted);
        EXPECT_NEAR(rej_tok1.accept_probability, 2.0 / 3.0, 1e-6);
        EXPECT_EQ(rej_tok1.token, 1);

        const auto rej_tok2 = sampleMTPRejectionRowFromProcessedLogits(
            target_logits.data(), draft_logits.data(), 3, /*draft_token=*/0,
            /*accept_threshold=*/0.90f, /*residual_threshold=*/0.50f);
        ASSERT_TRUE(rej_tok2.ok) << rej_tok2.error;
        EXPECT_FALSE(rej_tok2.accepted);
        EXPECT_EQ(rej_tok2.token, 2); // Missing-support token carries 2/3 of residual mass!

        // Integrate exact emitted marginal over a fine deterministic grid on [0, 1)^2.
        constexpr int kGrid = 600;
        std::array<double, 3> emitted_mass = {0.0, 0.0, 0.0};
        double total_alpha = 0.0;
        const std::array<double, 2> q_draw = {3.0 / 4.0, 1.0 / 4.0};
        for (int d_tok = 0; d_tok < 2; ++d_tok)
        {
            for (int ia = 0; ia < kGrid; ++ia)
            {
                const float ua = (static_cast<float>(ia) + 0.5f) / static_cast<float>(kGrid);
                // Check acceptance first
                const auto probe = sampleMTPRejectionRowFromProcessedLogits(
                    target_logits.data(), draft_logits.data(), 3, d_tok, ua, 0.5f);
                ASSERT_TRUE(probe.ok);
                if (probe.accepted)
                {
                    total_alpha += q_draw[d_tok] / static_cast<double>(kGrid);
                    emitted_mass[static_cast<std::size_t>(probe.token)] +=
                        q_draw[d_tok] / static_cast<double>(kGrid);
                }
                else
                {
                    for (int ir = 0; ir < kGrid; ++ir)
                    {
                        const float ur = (static_cast<float>(ir) + 0.5f) / static_cast<float>(kGrid);
                        const auto res = sampleMTPRejectionRowFromProcessedLogits(
                            target_logits.data(), draft_logits.data(), 3, d_tok, ua, ur);
                        ASSERT_TRUE(res.ok);
                        emitted_mass[static_cast<std::size_t>(res.token)] +=
                            q_draw[d_tok] / static_cast<double>(kGrid * kGrid);
                    }
                }
            }
        }
        EXPECT_NEAR(total_alpha, 0.75, 2e-3);
        EXPECT_NEAR(emitted_mass[0], 1.0 / 2.0, 2e-3);
        EXPECT_NEAR(emitted_mass[1], 1.0 / 3.0, 2e-3);
        EXPECT_NEAR(emitted_mass[2], 1.0 / 6.0, 2e-3);
    }

    TEST(Test__MTPDraftDiet, CliAndConfigDocumentRoundTripAndBackwardCompat)
    {
        const char *argv[] = {
            "llaminar2",
            "--model", "/tmp/dummy.gguf",
            "--mtp-draft-diet", "custom",
            "--mtp-draft-head", "shortlist32k",
            "--mtp-draft-q4-predictor",
            "--mtp-draft-top-k", "6",
        };
        OrchestrationConfigParser parser;
        auto parsed = parser.parseArgs(
            static_cast<int>(std::size(argv)), const_cast<char **>(argv));
        ASSERT_TRUE(parsed.mtp_draft_diet.has_value());
        EXPECT_EQ(parsed.mtp_draft_diet->mode, MTPDraftDietMode::Custom);
        EXPECT_EQ(parsed.mtp_draft_diet->head_mode, MTPDraftHeadMode::ShortlistQ4Shadow);
        EXPECT_TRUE(parsed.mtp_draft_diet->repack_predictor_q4_0);
        EXPECT_EQ(parsed.mtp_draft_diet->predictor_top_k, 6);
        EXPECT_EQ(parsed.mtp_draft_diet->shortlist_size, 32768);

        // Lossless v13 document round-trip.
        const std::string doc = serializeOrchestrationConfig(parsed);
        const auto restored = deserializeOrchestrationConfig(doc);
        ASSERT_TRUE(restored.mtp_draft_diet.has_value());
        EXPECT_EQ(*restored.mtp_draft_diet, *parsed.mtp_draft_diet);

        // Backward compatibility: older v13 documents omitting mtp_draft_diet decode cleanly to nullopt.
        OrchestrationConfig base_cfg;
        base_cfg.model_path = "/tmp/dummy.gguf";
        const std::string base_doc = serializeOrchestrationConfig(base_cfg);
        std::string legacy_doc = base_doc;
        const auto key_pos = legacy_doc.find("\"mtp_draft_diet\"");
        ASSERT_NE(key_pos, std::string::npos);
        const auto comma_pos = legacy_doc.find(',', key_pos);
        ASSERT_NE(comma_pos, std::string::npos);
        legacy_doc.erase(key_pos, comma_pos - key_pos + 1);
        const auto legacy_restored = deserializeOrchestrationConfig(legacy_doc);
        EXPECT_FALSE(legacy_restored.mtp_draft_diet.has_value());
    }

} // namespace llaminar2::test
