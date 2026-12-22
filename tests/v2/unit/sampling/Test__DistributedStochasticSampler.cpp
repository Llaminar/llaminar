/**
 * @file Test__DistributedStochasticSampler.cpp
 * @brief Device-free unit tests for Wave-3 H-5 (Track 14A + 11/14B) Zero-AllGather
 *        exact distributed stochastic sampling and partition-bounded MTP rejection.
 */
#include "execution/sampling/DistributedStochasticSampler.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

using namespace llaminar2;

namespace
{
    std::vector<DistributedLogitShardView> sliceContiguous(
        const std::vector<float> &full_logits,
        int num_shards)
    {
        std::vector<DistributedLogitShardView> shards;
        shards.reserve(static_cast<std::size_t>(num_shards));
        const std::size_t n = full_logits.size();
        const std::size_t base = n / static_cast<std::size_t>(num_shards);
        const std::size_t rem = n % static_cast<std::size_t>(num_shards);
        std::size_t offset = 0;
        for (int p = 0; p < num_shards; ++p)
        {
            const std::size_t len = base + (static_cast<std::size_t>(p) < rem ? 1u : 0u);
            DistributedLogitShardView v{};
            v.logits = full_logits.data() + offset;
            v.count = static_cast<int>(len);
            v.vocab_offset = static_cast<int>(offset);
            shards.push_back(v);
            offset += len;
        }
        return shards;
    }

    int centralizedFullVocabReference(
        const std::vector<float> &full_logits,
        const DistributedSamplingConfig &cfg,
        float threshold)
    {
        DistributedLogitShardView single{};
        single.logits = full_logits.data();
        single.count = static_cast<int>(full_logits.size());
        single.vocab_offset = 0;
        const auto res = sampleDistributed({&single, 1u}, cfg, threshold);
        return res.ok ? res.token_id : -1;
    }

    DistributedRejectionResult centralizedRejectionReference(
        const std::vector<float> &target_logits,
        const std::vector<float> &draft_logits,
        int draft_token_id,
        const DistributedSamplingConfig &cfg,
        float u_accept,
        float u_residual)
    {
        DistributedLogitShardView t{};
        t.logits = target_logits.data();
        t.count = static_cast<int>(target_logits.size());
        t.vocab_offset = 0;
        std::vector<DistributedLogitShardView> d_views;
        if (!draft_logits.empty())
        {
            DistributedLogitShardView d{};
            d.logits = draft_logits.data();
            d.count = static_cast<int>(draft_logits.size());
            d.vocab_offset = 0;
            d_views.push_back(d);
        }
        return verifyDistributedStochasticMTPRow({&t, 1u}, d_views, cfg, draft_token_id, u_accept, u_residual);
    }
} // namespace

TEST(DistributedStochasticSampler, OrderedFp32KeyMonotonicityAndSignedZero)
{
    const std::array<float, 11> vals{
        -std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::max(),
        -100.0f,
        -1.0f,
        -std::numeric_limits<float>::denorm_min(),
        -0.0f,
        +0.0f,
        std::numeric_limits<float>::denorm_min(),
        1.0f,
        100.0f,
        std::numeric_limits<float>::max(),
    };
    EXPECT_EQ(fp32ToOrderedKey(-0.0f), fp32ToOrderedKey(+0.0f));
    EXPECT_EQ(orderedKeyToFp32(fp32ToOrderedKey(-0.0f)), 0.0f);
    for (std::size_t i = 0; i + 1 < vals.size(); ++i)
    {
        const auto k0 = fp32ToOrderedKey(vals[i]);
        const auto k1 = fp32ToOrderedKey(vals[i + 1]);
        if (vals[i] == -0.0f && vals[i + 1] == +0.0f)
            EXPECT_EQ(k0, k1);
        else
            EXPECT_LT(k0, k1) << "i=" << i;
        if (vals[i] != -0.0f)
        {
            EXPECT_EQ(orderedKeyToFp32(k0), vals[i]);
        }
    }
}

TEST(DistributedStochasticSampler, FixedPointLatticeDefeatsFp32TreeOrderDrift)
{
    // Exact Track 14A witness: [0, -17, -17] where FP32 addition order
    // (1 + e^-17) + e^-17 != 1 + (e^-17 + e^-17) drifts across shardings.
    const std::vector<float> logits{0.0f, -17.0f, -17.0f};
    const auto w0 = quantizeNormalizedExpWeight(std::exp(0.0));
    const auto w1 = quantizeNormalizedExpWeight(std::exp(-17.0));
    const auto w2 = quantizeNormalizedExpWeight(std::exp(-17.0));
    EXPECT_EQ(w0, kDistributedExpLatticeUnit);
    EXPECT_GT(w1, 0ULL);
    EXPECT_EQ((w0 + w1) + w2, w0 + (w1 + w2));

    DistributedSamplingConfig cfg{};
    cfg.temperature = 1.0f;
    cfg.top_k = 0;
    cfg.top_p = 1.0f;

    const std::array<float, 6> thresholds{
        0.0f, 0.5f, 0.99999988f, 0.99999994f, 0.99999999f, std::nextafter(1.0f, 0.0f)};
    for (float u : thresholds)
    {
        const int ref = centralizedFullVocabReference(logits, cfg, u);
        for (int p : {2, 3})
        {
            const auto shards = sliceContiguous(logits, p);
            const auto dist = sampleDistributed(shards, cfg, u);
            EXPECT_TRUE(dist.ok);
            EXPECT_EQ(dist.token_id, ref) << "P=" << p << " u=" << u;
        }
    }
}

TEST(DistributedStochasticSampler, GreedyArgmaxLowerIdTieBreakAndByteBudget)
{
    const std::vector<float> logits{1.0f, 5.5f, 2.0f, 5.5f, -3.0f, 5.5f, 0.0f, 4.0f};
    for (int p : {1, 2, 3, 4, 8})
    {
        const auto shards = sliceContiguous(logits, p);
        const auto res = sampleDistributedGreedy(shards);
        EXPECT_TRUE(res.ok);
        EXPECT_EQ(res.token_id, 1);
        EXPECT_EQ(res.wire_bytes_per_rank, p > 1 ? 8u : 0u);
    }

    const std::vector<float> s0{5.5f, 1.0f};
    const std::vector<float> s1{5.5f, 2.0f};
    std::vector<DistributedLogitShardView> reversed{
        {.logits = s1.data(), .count = 2, .vocab_offset = 10, .global_token_ids = nullptr},
        {.logits = s0.data(), .count = 2, .vocab_offset = 2, .global_token_ids = nullptr},
    };
    const auto res = sampleDistributedGreedy(reversed);
    EXPECT_TRUE(res.ok);
    EXPECT_EQ(res.token_id, 2);
}

TEST(DistributedStochasticSampler, Flat248320QfnWitnessExactNucleus223488)
{
    // Exact Track 14A Qwen3.5/QFN flat-vocab tie witness:
    // V = 248,320 equal logits, top_p = 0.9 -> nucleus must contain EXACTLY
    // ceil(0.9 * 248,320) = 223,488 lowest-ID tokens [0..223487].
    constexpr std::size_t V = 248320;
    const std::vector<float> logits(V, 1.25f);
    DistributedSamplingConfig cfg{};
    cfg.temperature = 1.0f;
    cfg.top_k = 0;
    cfg.top_p = 0.9f;

    const auto shards4 = sliceContiguous(logits, 4);
    const std::array<float, 6> us{0.0f, 0.1f, 0.25f, 0.5f, 0.75f, std::nextafter(1.0f, 0.0f)};
    for (float u : us)
    {
        cfg.nucleus_radix = NucleusSearchRadix::Radix16;
        const auto r16 = sampleDistributed(shards4, cfg, u);
        cfg.nucleus_radix = NucleusSearchRadix::Binary32;
        const auto b32 = sampleDistributed(shards4, cfg, u);
        const int ref = centralizedFullVocabReference(logits, cfg, u);

        EXPECT_TRUE(r16.ok);
        EXPECT_TRUE(b32.ok);
        EXPECT_EQ(r16.token_id, ref) << "u=" << u;
        EXPECT_EQ(b32.token_id, ref) << "u=" << u;
        EXPECT_EQ(r16.nucleus_cutoff_key, b32.nucleus_cutoff_key);
        EXPECT_EQ(r16.kept_token_count, 223488u);
        EXPECT_GE(r16.token_id, 0);
        EXPECT_LT(r16.token_id, 223488);
        EXPECT_LE(r16.score_probe_rounds, 8);
        EXPECT_EQ(r16.tie_id_probe_rounds, 0);
    }

    cfg.nucleus_radix = NucleusSearchRadix::Radix16;
    const auto upper = sampleDistributed(shards4, cfg, std::nextafter(1.0f, 0.0f));
    EXPECT_TRUE(upper.ok);
    EXPECT_EQ(upper.token_id, 223487);
}

TEST(DistributedStochasticSampler, InterleavedNonContiguousGlobalIdTieSplit)
{
    // Exact Track 14A interleaved global ID witness:
    // Shard 0 owns global IDs {0, 2}, Shard 1 owns global IDs {1, 3}.
    // All 4 logits equal, top_p = 0.5 -> nucleus must be {0, 1}, NOT {0, 2}!
    const std::array<float, 2> s0_vals{2.0f, 2.0f};
    const std::array<std::int32_t, 2> s0_ids{0, 2};
    const std::array<float, 2> s1_vals{2.0f, 2.0f};
    const std::array<std::int32_t, 2> s1_ids{1, 3};
    std::vector<DistributedLogitShardView> shards{
        {.logits = s0_vals.data(), .count = 2, .vocab_offset = 0, .global_token_ids = s0_ids.data()},
        {.logits = s1_vals.data(), .count = 2, .vocab_offset = 0, .global_token_ids = s1_ids.data()},
    };
    EXPECT_FALSE(areShardsContiguousIdOrdered(shards));

    DistributedSamplingConfig cfg{};
    cfg.temperature = 1.0f;
    cfg.top_k = 0;
    cfg.top_p = 0.5f;

    const auto low = sampleDistributed(shards, cfg, 0.1f);
    const auto high = sampleDistributed(shards, cfg, 0.9f);
    EXPECT_TRUE(low.ok);
    EXPECT_TRUE(high.ok);
    EXPECT_EQ(low.token_id, 0);
    EXPECT_EQ(high.token_id, 1);
    EXPECT_EQ(low.kept_token_count, 2u);
}

TEST(DistributedStochasticSampler, FullSupportTopKTopPMinPAndPenaltiesMatchCentralized)
{
    std::mt19937 rng(20261211u);
    std::normal_distribution<float> norm(0.0f, 3.2f);
    std::uniform_real_distribution<float> unif(0.0f, 1.0f);

    constexpr std::size_t V = 4096;
    std::vector<float> logits(V);
    std::vector<std::int32_t> counts(V, 0);
    const std::array<std::int32_t, 3> spec_prefix{17, 1029, 3100};
    for (std::size_t i = 0; i < V; ++i)
    {
        logits[i] = norm(rng);
        if (i % 19 == 0)
            counts[i] = static_cast<std::int32_t>((i % 5) + 1);
    }
    logits[17] = 9.25f;
    logits[1029] = 9.25f;
    logits[2051] = 9.25f;
    logits[3100] = 8.5f;
    logits[3101] = 8.5f;

    struct Case
    {
        float temp;
        int top_k;
        float top_p;
        float min_p;
        bool penalties;
    };
    const std::array<Case, 10> cases{{
        {0.7f, 0, 1.0f, 0.0f, false},
        {0.7f, 0, 0.9f, 0.0f, false},
        {0.7f, 0, 0.95f, 0.05f, false},
        {0.7f, 0, 0.5f, 0.1f, true},
        {1.3f, 0, 0.85f, 0.02f, true},
        {0.7f, 40, 0.95f, 0.0f, false},
        {0.7f, 40, 0.9f, 0.05f, true},
        {1.0f, 256, 0.92f, 0.01f, false},
        {0.5f, 512, 0.8f, 0.0f, true},
        {0.0f, 0, 1.0f, 0.0f, true},
    }};

    for (const auto &c : cases)
    {
        DistributedSamplingConfig cfg{};
        cfg.temperature = c.temp;
        cfg.top_k = c.top_k;
        cfg.top_p = c.top_p;
        cfg.min_p = c.min_p;
        if (c.penalties)
        {
            cfg.penalties.repetition_penalty = 1.15f;
            cfg.penalties.frequency_penalty = 0.08f;
            cfg.penalties.presence_penalty = 0.2f;
            cfg.penalties.durable_token_counts = counts.data();
            cfg.penalties.durable_token_counts_size = static_cast<int>(counts.size());
            cfg.penalties.speculative_prefix_tokens = spec_prefix.data();
            cfg.penalties.speculative_prefix_length = static_cast<int>(spec_prefix.size());
        }
        for (int draw = 0; draw < 12; ++draw)
        {
            const float u = unif(rng);
            const int ref = centralizedFullVocabReference(logits, cfg, u);
            for (int p : {2, 3, 4, 7})
            {
                const auto shards = sliceContiguous(logits, p);
                cfg.nucleus_radix = NucleusSearchRadix::Radix16;
                const auto r16 = sampleDistributed(shards, cfg, u);
                EXPECT_TRUE(r16.ok);
                EXPECT_EQ(r16.token_id, ref)
                    << "temp=" << c.temp << " top_k=" << c.top_k << " top_p=" << c.top_p
                    << " min_p=" << c.min_p << " pen=" << c.penalties << " P=" << p << " u=" << u;
                if (c.top_k <= 0 && c.temp > 0.0f && c.top_p < 1.0f)
                {
                    cfg.nucleus_radix = NucleusSearchRadix::Binary32;
                    const auto b32 = sampleDistributed(shards, cfg, u);
                    EXPECT_TRUE(b32.ok);
                    EXPECT_EQ(b32.token_id, ref);
                    EXPECT_EQ(r16.nucleus_cutoff_key, b32.nucleus_cutoff_key);
                }
            }
        }
    }
}

TEST(DistributedStochasticSampler, RationalRejectionPrecisionAnd1225Pairs)
{
    // Witness: m = 8388608, z = 8388607.5, alpha = 0.65 (FP64 keeps exact rational ratio).
    {
        const double m = 8388608.0;
        const double z = 8388607.5;
        const double alpha = 0.65;
        const double ratio = z / m;
        EXPECT_LT(ratio, 1.0);
        EXPECT_GT(ratio, alpha);
    }

    DistributedSamplingConfig cfg{};
    cfg.temperature = 1.0f;
    cfg.top_k = 0;
    cfg.top_p = 1.0f;

    int total_pairs = 0;
    int accepted_count = 0;
    int rejected_count = 0;
    for (int p_num = 1; p_num <= 35; ++p_num)
    {
        for (int q_num = 1; q_num <= 35; ++q_num)
        {
            ++total_pairs;
            const double p0 = static_cast<double>(p_num) / 40.0;
            const double q0 = static_cast<double>(q_num) / 40.0;
            const double p_rem = (1.0 - p0) / 3.0;
            const double q_rem = (1.0 - q0) / 3.0;
            const std::vector<float> t_logits{
                static_cast<float>(std::log(p0)),
                static_cast<float>(std::log(p_rem * 1.3)),
                static_cast<float>(std::log(p_rem * 0.9)),
                static_cast<float>(std::log(p_rem * 0.8)),
            };
            const std::vector<float> d_logits{
                static_cast<float>(std::log(q0)),
                static_cast<float>(std::log(q_rem * 0.7)),
                static_cast<float>(std::log(q_rem * 1.2)),
                static_cast<float>(std::log(q_rem * 1.1)),
            };
            const float u_acc = static_cast<float>((total_pairs * 29) % 97) / 97.0f;
            const float u_res = static_cast<float>((total_pairs * 43) % 89) / 89.0f;

            const auto ref = centralizedRejectionReference(t_logits, d_logits, 0, cfg, u_acc, u_res);
            const auto t_shards = sliceContiguous(t_logits, 4);
            const auto d_shards = sliceContiguous(d_logits, 4);
            const auto dist = verifyDistributedStochasticMTPRow(
                t_shards, d_shards, cfg, 0, u_acc, u_res);

            EXPECT_TRUE(ref.ok);
            EXPECT_TRUE(dist.ok);
            EXPECT_EQ(dist.accepted, ref.accepted) << "p_num=" << p_num << " q_num=" << q_num;
            EXPECT_EQ(dist.token_id, ref.token_id) << "p_num=" << p_num << " q_num=" << q_num;
            EXPECT_NEAR(dist.accept_probability, ref.accept_probability, 1e-12);
            if (dist.accepted)
            {
                ++accepted_count;
                EXPECT_EQ(dist.token_id, 0);
                EXPECT_EQ(dist.wire_bytes_per_rank, 12u); // Exact Track 14A 12 B/rank/row record
            }
            else
            {
                ++rejected_count;
                EXPECT_GT(dist.residual_total, 0.0);
                EXPECT_GE(dist.token_id, 0);
                EXPECT_LT(dist.token_id, 4);
            }
        }
    }
    EXPECT_EQ(total_pairs, 1225);
    EXPECT_GT(accepted_count, 300);
    EXPECT_GT(rejected_count, 250);
}

TEST(DistributedStochasticSampler, OneHotDraftRejectionMatchesCentralized)
{
    const std::vector<float> t_logits{3.0f, 2.5f, 1.0f, -0.5f, 2.5f, 0.0f, -2.0f, 1.5f};
    DistributedSamplingConfig cfg{};
    cfg.temperature = 0.8f;
    cfg.top_k = 0;
    cfg.top_p = 1.0f;

    const auto t_shards = sliceContiguous(t_logits, 4);
    for (int draft_tok = 0; draft_tok < 8; ++draft_tok)
    {
        for (float u_acc : {0.01f, 0.25f, 0.75f, 0.99f})
        {
            for (float u_res : {0.0f, 0.33f, 0.67f, 0.999f})
            {
                const auto ref = centralizedRejectionReference(t_logits, {}, draft_tok, cfg, u_acc, u_res);
                const auto dist = verifyDistributedStochasticMTPRow(
                    t_shards, {}, cfg, draft_tok, u_acc, u_res);
                EXPECT_TRUE(dist.ok);
                EXPECT_EQ(dist.accepted, ref.accepted);
                EXPECT_EQ(dist.token_id, ref.token_id);
                if (!dist.accepted)
                {
                    EXPECT_NE(dist.token_id, draft_tok);
                }
            }
        }
    }
}

TEST(DistributedStochasticSampler, Track11And14BPartitionEnclosureDyadicWitnesses)
{
    // Exact Track 11/14B dyadic witnesses: Z in [8, 12]
    // opened_mass = 8.0, shift_m = 0.0, T = 1.0, unopened block of 4 tokens in [-inf, 0.0] => Z_lo = 8, Z_hi = 12.
    const std::array<UnopenedScoreBlock, 1> blocks{{
        {.lower_score = -1000.0, .upper_score = 0.0, .count = 4u},
    }};
    const auto enc = computePartitionEnclosure(
        /*opened_mass=*/8.0, /*shift_m=*/0.0, /*temperature=*/1.0, blocks);
    EXPECT_TRUE(enc.valid);
    EXPECT_NEAR(enc.z_lo, 8.0, 1e-12);
    EXPECT_DOUBLE_EQ(enc.z_hi, 12.0);
    EXPECT_TRUE(canCertifyOpenedGroupExit(0.5, enc));  // 0.5 < 8/12 = 0.6667
    EXPECT_FALSE(canCertifyOpenedGroupExit(0.75, enc)); // 0.75 >= 8/12

    // For draft_unnorm_p = 7.2, q = 1.0: p_lo = 7.2/12 = 0.60, p_hi = 7.2/8 = 0.90.
    // u = 2400/4096 = 0.5859375 <= 0.60 => CertifyAccept!
    EXPECT_EQ(
        classifyPartitionBoundedRejection(7.2, 1.0, 2400.0 / 4096.0, enc),
        PartitionRejectionDecision::CertifyAccept);
    // For draft_unnorm_p = 2.5, q = 1.0: p_lo = 2.5/12 = 0.2083, p_hi = 2.5/8 = 0.3125.
    // u = 1376/4096 = 0.3359375 > 0.3125 => CertifyReject!
    EXPECT_EQ(
        classifyPartitionBoundedRejection(2.5, 1.0, 1376.0 / 4096.0, enc),
        PartitionRejectionDecision::CertifyReject);
    // Indeterminate in [p_lo, p_hi]:
    EXPECT_EQ(
        classifyPartitionBoundedRejection(7.2, 1.0, 0.75, enc),
        PartitionRejectionDecision::NeedsRefinement);

    // Fixed-CDF token certification: interval [prefix_a, prefix_b) = [2.0, 5.0),
    // a <= u * Z_lo && u * Z_hi < b => u in [2/8=0.25, 5/12=0.4166).
    EXPECT_TRUE(canCertifyFixedCdfToken(0.35, 2.0, 5.0, enc));
    EXPECT_FALSE(canCertifyFixedCdfToken(0.20, 2.0, 5.0, enc));
    EXPECT_FALSE(canCertifyFixedCdfToken(0.45, 2.0, 5.0, enc));

    // Integration with verifyDistributedStochasticMTPRow: certified early accept incurs 0 wire bytes!
    const std::vector<float> t_logits{3.0f, 0.0f, 0.0f, 0.0f};
    DistributedSamplingConfig cfg{};
    cfg.temperature = 1.0f;
    cfg.top_k = 0;
    cfg.top_p = 1.0f;
    const auto t_shards = sliceContiguous(t_logits, 4);
    const std::array<UnopenedScoreBlock, 1> rem_blocks{{
        {.lower_score = -10.0, .upper_score = 0.0, .count = 3u},
    }};
    const auto exact_enc = computePartitionEnclosure(1.0, 3.0, 1.0, rem_blocks);
    const auto early = verifyDistributedStochasticMTPRow(
        t_shards, {}, cfg, 0, /*accept_threshold=*/0.1f, /*residual_threshold=*/0.5f,
        &exact_enc, /*optional_draft_unnorm_p=*/1.0, /*optional_draft_q=*/1.0);
    EXPECT_TRUE(early.ok);
    EXPECT_TRUE(early.accepted);
    EXPECT_TRUE(early.certified_by_partition_enclosure);
    EXPECT_EQ(early.token_id, 0);
    EXPECT_EQ(early.wire_bytes_per_rank, 0u);
}
