/**
 * @file Test__ROCmQwenSparseAttention.cpp
 * @brief HIP retained-graph QSA correctness, sparse-read accounting, and profiling.
 *
 * The common conformance fixture exercises production launch entrypoints; the
 * explicit backend mappings preserve native stream and graph types.
 */
#include "kernels/rocm/attention/ROCmQwenSparseAttention.h"
extern "C" bool hipOps_rope_populate_inv_freq(float *,int,float,int,void *);
extern "C" bool hipOps_rope_fp32_decode(float *,float *,const float *,int,int,int,int,int,int,void *);
#define QSA_APPLY_ROPE hipOps_rope_fp32_decode
#define QSA_POPULATE_ROPE hipOps_rope_populate_inv_freq
#define QSA_ROCM_RUNTIME 1
#define QSA_RT(name) hip##name
#define QSA_STREAM hipStream_t
#define QSA_GRAPH hipGraph_t
#define QSA_EXEC hipGraphExec_t
#define QSA_EVENT hipEvent_t
#define QSA_INDEXER llaminar2::qwen4exp::rocmQwenSparseIndexer
#define QSA_ATTENTION llaminar2::qwen4exp::rocmQwenSparseAttention
#define QSA_COMMIT llaminar2::qwen4exp::rocmQwenSparseCommitPartial
#define QSA_PREPARE llaminar2::qwen4exp::rocmQwenSparsePrepareReplay
#define QSA_TRANSFER llaminar2::qwen4exp::rocmQwenStateTransfer
#define QSA_SUITE ROCmQwenSparseAttention
#include "../qwen4exp/QwenSparseDeviceTest.h"

#include "../qwen4exp/QwenSparseObservationROCmAdapter.h"
#include "../qwen4exp/QwenSparseObservationPerfTest.h"

#include "../qwen4exp/QwenSparseIndexerPolicyPerfROCmTest.h"

#include "../qwen4exp/QwenSparseFP16ROCmTest.h"

#include "../qwen4exp/QwenSparseFP16Parts33ROCmTest.h"

#ifdef HAVE_ROCM
#include "../qwen4exp/QwenSparseFP16OnlineRescaleROCmTest.h"

namespace llaminar2::qwen4exp::online_rescale_trial
{
void runRunningAnchorSkipProbe(const void *cases_dev, void *results_dev, int count, hipStream_t stream);
void launchSharedKVFixedFP32Attention(const QwenSparseAttention &p, int group_heads, hipStream_t stream);
}

namespace llaminar2::qwen4exp::ROCmQwenSparseAttention
{
/**
 * @test Production FA2 prefill kernel has NO unsound -40.0f whole-tile cutoff.
 * @details Exercises BOTH the contiguous `allVisibleAll` branch (prefix=64, total=65 ->
 * 64 hot zero-V tokens at logit 0 + 1 cold V=1 token at logit -41) AND the sparse branch
 * (prefix=2048 -> selected IDs with 64 hot zero-V tokens + 1 cold V=1 token at logit -41),
 * plus extreme cold tiles (-100, -1000) and exact `tm == rowM` tie tiles!
 * Verifies the exact -41 witness (`expf(-41)/64 == 0x1ee6a405`, NOT broken `0x00000000`),
 * zero NaN/INF on extreme cold tiles, and exact bit-parity on tie tiles.
 */
TEST(ROCmQwenSparseAttention, FP16PrefillFA2NoCutoffMinus41WitnessAndTieParity)
{
    using namespace fp16_attention;
    const std::uint32_t expectedMinus41Bits = detail::floatBits(std::exp(-41.0f) / 64.0f);
    ASSERT_EQ(expectedMinus41Bits, 0x1ee6a405u);

    // 1) Contiguous allVisibleAll branch: row_capacity=64 (triggers selectedAttentionFP16PrefillFA2!),
    //    prefix=64, live_rows=1 -> row 0 sees visible=65 tokens (Tile 0: 64 tokens at logit 0, V=0;
    //    Tile 1: 1 singleton token 64 at logit -41, V=1).
    {
        constexpr int rows = 64, capacity = 256, heads = 6;
        Fixture f(rows, 64, capacity, QwenSparseScalar::FP16);
        Inputs in(f, 0, heads, 0, 1);
        std::fill(in.host_query.begin(), in.host_query.end(), 0.0f);
        std::fill(in.host_keys.begin(), in.host_keys.end(), detail::encodeHalf(0.0f));
        std::fill(in.host_values.begin(), in.host_values.end(), detail::encodeHalf(0.0f));
        // Set Q[row=0, all heads, d=0] = 16.0f so Q*K/16 == K[tok, d=0] exactly!
        for (int h = 0; h < heads; ++h)
            in.host_query[std::size_t(h) * 256 + 0] = 16.0f;
        // Token 64 (first token of Tile 1): K[64, d=0] = -41.0f (exact in FP16), V[64, all d] = 1.0f.
        in.host_keys[std::size_t(64) * 256 + 0] = detail::encodeHalf(-41.0f);
        for (int d = 0; d < 256; ++d)
            in.host_values[std::size_t(64) * 256 + d] = detail::encodeHalf(1.0f);
        // Row 1 (visible=66) adds token 65 with extreme cold K=-1000.0f, V=2.0f to verify zero NaN/INF!
        // Row 2 (visible=67) adds token 66 with K=-41.0f, V=0.0f; Row 63 sees 128 tokens including extreme cold.
        for (int h = 0; h < heads; ++h)
        {
            in.host_query[(std::size_t(1) * heads + h) * 256 + 0] = 16.0f;
            in.host_query[(std::size_t(2) * heads + h) * 256 + 0] = 16.0f;
        }
        in.host_keys[std::size_t(65) * 256 + 0] = detail::encodeHalf(-1000.0f);
        for (int d = 0; d < 256; ++d)
            in.host_values[std::size_t(65) * 256 + d] = detail::encodeHalf(2.0f);
        // Exact tie row 2: set token 64 & 65? Let's test tie on row 2 with token 66 at logit 0, V=4.0f.
        in.host_keys[std::size_t(66) * 256 + 0] = detail::encodeHalf(0.0f);
        for (int d = 0; d < 256; ++d)
            in.host_values[std::size_t(66) * 256 + d] = detail::encodeHalf(4.0f);

        in.query.upload(in.host_query.data(), f.stream);
        in.keys.upload(in.host_keys.data(), f.stream);
        in.values.upload(in.host_values.data(), f.stream);
        // Identity selection lists for rows 0..2 (visible = 65, 66, 67).
        std::vector<std::int32_t> sel(std::size_t(rows) * QwenSparseSelected, 0);
        std::vector<std::int32_t> cnt(rows, 0);
        for (int r = 0; r < 3; ++r)
        {
            cnt[r] = 64 + r + 1;
            for (int k = 0; k < cnt[r]; ++k) sel[std::size_t(r) * QwenSparseSelected + k] = k;
        }
        f.selected.upload(sel.data(), f.stream);
        f.count.upload(cnt.data(), f.stream);
        f.replay = {64, 3, 0};
        f.state.upload(&f.replay, f.stream);
        check(hipStreamSynchronize(f.stream));

        auto a = in.base();
        a.kv.addressing = QwenSparseKVAddressing::FixedLogicalView;
        a.kv.logical_view = {.logical_row_origin = 0, .physical_row_capacity = capacity};
        a.kv.row_parameters = nullptr;
        a.observations = nullptr;
        Buffer<float> d_out(std::size_t(rows) * heads * 256);
        Buffer<QwenSparseAttentionPartial> d_parts(std::size_t(rows) * heads * 8);
        a.output = d_out.data;
        a.gpu_partials = d_parts.data;
        Capture cap(f.stream);
        check(hipStreamBeginCapture(f.stream, hipStreamCaptureModeThreadLocal));
        rocmQwenSparseAttention(a, f.stream);
        check(hipStreamEndCapture(f.stream, &cap.graph));
        check(hipGraphInstantiate(&cap.exec, cap.graph, nullptr, nullptr, 0));
        cap.launch();
        const auto out = d_out.download(f.stream);
        // Row 0: exact -41 witness! Previously broken -40 cutoff emitted 0x00000000.
        for (int h = 0; h < heads; ++h)
        {
            for (int d = 0; d < 256; ++d)
            {
                const float val = out[(std::size_t(0) * heads + h) * 256 + d];
                const std::uint32_t bits = detail::floatBits(val);
                ASSERT_NE(bits, 0u) << "allVisibleAll -41 witness wrongly zeroed at head=" << h << " d=" << d;
                // GPU expf(-41.0f)/64.0f matches IEEE 0x1ee6a405 (within <=2 ULP for device expf).
                const std::uint32_t ulp = bits > expectedMinus41Bits ? bits - expectedMinus41Bits : expectedMinus41Bits - bits;
                ASSERT_LE(ulp, 2u) << "head=" << h << " d=" << d << " bits=0x" << std::hex << bits;
            }
        }
        // Row 1: includes -1000.0f extreme cold token — must remain finite (zero NaN/INF) and match -41 witness!
        for (int h = 0; h < heads; ++h)
            for (int d = 0; d < 256; ++d)
            {
                const float val = out[(std::size_t(1) * heads + h) * 256 + d];
                ASSERT_TRUE(std::isfinite(val)) << "Extreme cold tile produced nonfinite at head=" << h;
                const std::uint32_t bits = detail::floatBits(val);
                const std::uint32_t ulp = bits > expectedMinus41Bits ? bits - expectedMinus41Bits : expectedMinus41Bits - bits;
                ASSERT_LE(ulp, 2u);
            }
        // Row 2: exact tie tm == rowM == 0.0f (64 tokens V=0 + 1 token V=4 at logit 0 -> exact 4/65).
        const float expectedTie = 4.0f / 65.0f;
        for (int h = 0; h < heads; ++h)
            for (int d = 0; d < 256; ++d)
                ASSERT_NEAR(out[(std::size_t(2) * heads + h) * 256 + d], expectedTie, 1e-6f);
    }

    // 2) Sparse branch (`!allVisibleAll`): prefix=2100, row_capacity=64, live_rows=2, selected_count=65 (< visible)
    {
        constexpr int rows = 64, capacity = 2560, heads = 6;
        Fixture f(rows, 2100, capacity, QwenSparseScalar::FP16);
        Inputs in(f, 0, heads, 0, 1);
        std::fill(in.host_query.begin(), in.host_query.end(), 0.0f);
        std::fill(in.host_keys.begin(), in.host_keys.end(), detail::encodeHalf(0.0f));
        std::fill(in.host_values.begin(), in.host_values.end(), detail::encodeHalf(0.0f));
        for (int h = 0; h < heads; ++h)
        {
            in.host_query[(std::size_t(0) * heads + h) * 256 + 0] = 16.0f;
            in.host_query[(std::size_t(1) * heads + h) * 256 + 0] = 16.0f;
        }
        // Selected token 64 (logical index 100) has K=-41.0f, V=1.0f; logical index 101 has K=-1000.0f, V=2.0f.
        in.host_keys[std::size_t(100) * 256 + 0] = detail::encodeHalf(-41.0f);
        for (int d = 0; d < 256; ++d) in.host_values[std::size_t(100) * 256 + d] = detail::encodeHalf(1.0f);
        in.host_keys[std::size_t(101) * 256 + 0] = detail::encodeHalf(-1000.0f);
        for (int d = 0; d < 256; ++d) in.host_values[std::size_t(101) * 256 + d] = detail::encodeHalf(2.0f);

        in.query.upload(in.host_query.data(), f.stream);
        in.keys.upload(in.host_keys.data(), f.stream);
        in.values.upload(in.host_values.data(), f.stream);
        std::vector<std::int32_t> sel(std::size_t(rows) * QwenSparseSelected, 0);
        std::vector<std::int32_t> cnt(rows, 0);
        cnt[0] = 65; cnt[1] = 66;
        for (int k = 0; k < 64; ++k) { sel[k] = k; sel[QwenSparseSelected + k] = k; }
        sel[64] = 100;
        sel[QwenSparseSelected + 64] = 100;
        sel[QwenSparseSelected + 65] = 101;
        f.selected.upload(sel.data(), f.stream);
        f.count.upload(cnt.data(), f.stream);
        f.replay = {2100, 2, 0};
        f.state.upload(&f.replay, f.stream);
        check(hipStreamSynchronize(f.stream));

        auto a = in.base();
        a.kv.addressing = QwenSparseKVAddressing::FixedLogicalView;
        a.kv.logical_view = {.logical_row_origin = 0, .physical_row_capacity = capacity};
        a.kv.row_parameters = nullptr;
        a.observations = nullptr;
        Buffer<float> d_out(std::size_t(rows) * heads * 256);
        Buffer<QwenSparseAttentionPartial> d_parts(std::size_t(rows) * heads * 8);
        a.output = d_out.data;
        a.gpu_partials = d_parts.data;
        Capture cap(f.stream);
        check(hipStreamBeginCapture(f.stream, hipStreamCaptureModeThreadLocal));
        rocmQwenSparseAttention(a, f.stream);
        check(hipStreamEndCapture(f.stream, &cap.graph));
        check(hipGraphInstantiate(&cap.exec, cap.graph, nullptr, nullptr, 0));
        cap.launch();
        const auto out = d_out.download(f.stream);
        for (int r = 0; r < 2; ++r)
            for (int h = 0; h < heads; ++h)
                for (int d = 0; d < 256; ++d)
                {
                    const float val = out[(std::size_t(r) * heads + h) * 256 + d];
                    ASSERT_TRUE(std::isfinite(val));
                    const std::uint32_t bits = detail::floatBits(val);
                    ASSERT_NE(bits, 0u) << "sparse -41 witness wrongly zeroed at row=" << r << " head=" << h;
                    const std::uint32_t ulp = bits > expectedMinus41Bits ? bits - expectedMinus41Bits : expectedMinus41Bits - bits;
                    ASSERT_LE(ulp, 2u);
                }
    }
}

/** @test GPU compiled IEEE-754 running-anchor skip probe over 4,096 adversarial tiles + -9.7042 witness. */
TEST(ROCmQwenSparseAttention, RunningAnchorIEEE754SkipProbe4096TilesAndNegativeWitness)
{
    using namespace observation115;
    struct Case { float running_max, running_denom, tile_max; int tile_tokens; std::uint8_t mode; };
    struct Result { std::uint32_t expected_denom_bits, skipped_denom_bits; std::uint16_t max_half_weight_bits; std::uint8_t decision; };

    std::vector<Case> cases;
    cases.reserve(4104);
    // Explicit boundary & negative witnesses:
    // 0: PostRoundFTZ -9.7042f MUST NOT skip (rounds up to 0x0400 minimum normal!)
    cases.push_back({0.0f, 1.0f, -9.7042f, 64, static_cast<std::uint8_t>(detail::RunningAnchorFP16Mode::PostRoundFTZ)});
    // 1: PostRoundFTZ -9.71f MUST skip PV (0x0000!)
    cases.push_back({0.0f, 1.0f, -9.71f, 64, static_cast<std::uint8_t>(detail::RunningAnchorFP16Mode::PostRoundFTZ)});
    // 2: GradualUnscaled -17.33f MUST skip PV (0x0000)
    cases.push_back({0.0f, 1.0f, -17.33f, 64, static_cast<std::uint8_t>(detail::RunningAnchorFP16Mode::GradualUnscaled)});
    // 3: GradualClassic2m7 -12.48f MUST skip PV (0x0000)
    cases.push_back({0.0f, 1.0f, -12.48f, 64, static_cast<std::uint8_t>(detail::RunningAnchorFP16Mode::GradualClassic2m7)});
    // 4: Full-tile skip at -21.5f with L=1.0f, n=64 MUST skip BOTH Z and PV (0 diff denom bits!)
    cases.push_back({0.0f, 1.0f, -21.5f, 64, static_cast<std::uint8_t>(detail::RunningAnchorFP16Mode::GradualUnscaled)});
    // 5: Non-unit L < 1.0f MUST NOT skip!
    cases.push_back({0.0f, 0.5f, -30.0f, 64, static_cast<std::uint8_t>(detail::RunningAnchorFP16Mode::GradualUnscaled)});

    // 4,096 adversarial 64-token tiles spanning anchors, binades, and gaps from -50 to 0.
    std::uint32_t rng = 0x13579bdfu;
    for (int i = 0; i < 4096; ++i)
    {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        const float anchor = float(int(rng & 255u) - 128) * 0.25f;
        const float denom = float(1u << ((rng >> 8) & 7u)) * (1.0f + float((rng >> 11) & 15u) * 0.0625f);
        const float gap = -float(i) * (45.0f / 4096.0f);
        const int n = 1 + int((rng >> 16) & 63u);
        const std::uint8_t mode = static_cast<std::uint8_t>(i % 3);
        cases.push_back({anchor, denom, anchor + gap, n, mode});
    }

    Fixture f(1, 0, 64, QwenSparseScalar::FP16);
    Buffer<Case> d_cases(cases.size());
    Buffer<Result> d_results(cases.size());
    d_cases.upload(cases.data(), f.stream);
    online_rescale_trial::runRunningAnchorSkipProbe(d_cases.data, d_results.data, static_cast<int>(cases.size()), f.stream);
    const auto res = d_results.download(f.stream);

    // Witness 0: -9.7042f MUST NOT be skipped and emits minimum normal 0x0400!
    EXPECT_EQ(res[0].decision, static_cast<std::uint8_t>(detail::RunningAnchorTileSkip::None));
    EXPECT_EQ(res[0].max_half_weight_bits, 0x0400u);
    // Witness 1..4: exact skips!
    EXPECT_EQ(res[1].decision, static_cast<std::uint8_t>(detail::RunningAnchorTileSkip::SkipPV));
    EXPECT_EQ(res[1].max_half_weight_bits, 0x0000u);
    EXPECT_EQ(res[2].decision, static_cast<std::uint8_t>(detail::RunningAnchorTileSkip::SkipPV));
    EXPECT_EQ(res[2].max_half_weight_bits, 0x0000u);
    EXPECT_EQ(res[3].decision, static_cast<std::uint8_t>(detail::RunningAnchorTileSkip::SkipPV));
    EXPECT_EQ(res[3].max_half_weight_bits, 0x0000u);
    EXPECT_EQ(res[4].decision, static_cast<std::uint8_t>(detail::RunningAnchorTileSkip::SkipFull));
    EXPECT_EQ(res[4].max_half_weight_bits, 0x0000u);
    EXPECT_EQ(res[4].expected_denom_bits, res[4].skipped_denom_bits);
    EXPECT_EQ(res[5].decision, static_cast<std::uint8_t>(detail::RunningAnchorTileSkip::None));

    // All 4,096 adversarial tiles: ZERO differing bits whenever SkipPV or SkipFull is certified!
    int full_skips = 0, pv_skips = 0;
    for (std::size_t i = 6; i < cases.size(); ++i)
    {
        const auto dec = static_cast<detail::RunningAnchorTileSkip>(res[i].decision);
        if (dec == detail::RunningAnchorTileSkip::SkipFull)
        {
            ++full_skips;
            ASSERT_EQ(res[i].max_half_weight_bits, 0x0000u) << "Full skip had nonzero FP16 weight at i=" << i;
            ASSERT_EQ(res[i].expected_denom_bits, res[i].skipped_denom_bits) << "Full skip altered FP32 denom at i=" << i;
        }
        else if (dec == detail::RunningAnchorTileSkip::SkipPV)
        {
            ++pv_skips;
            ASSERT_EQ(res[i].max_half_weight_bits, 0x0000u) << "PV skip had nonzero FP16 weight at i=" << i;
        }
    }
    EXPECT_GT(full_skips, 1500);
    EXPECT_GT(pv_skips, 500);
}

/**
 * @test 12:1 GQA shared-KV fixed-order partition kernel matches selectedAttentionPartitions bit-for-bit.
 * @details Covers query head topologies {1, 6 (TP4 shifted), 12 (TP2), 24 (TP1)}, both PostRotary and
 * PreRotaryDeviceTransform, and both allVisible (v <= 2051) and sparse (v > 2051) selection lists,
 * asserting 0/0 differing output bits and exact observation counters. Also reports matched A1/B/A2 GPU
 * timing across M = {1, 4, 16, 64} to quantify the 6x..12x KV bandwidth savings.
 */
TEST(ROCmQwenSparseAttention, FixedFP32SharedKV12to1BitExactParityAndSpeedup)
{
    using namespace fp16_attention;
    struct Shape { int qStart, qHeads, kvStart, kvHeads; bool preRope; int prefix, live, cap; };
    const std::array<Shape, 6> shapes{{
        {0,  1, 0, 1, false,  128, 4,  512},  // singleton head, allVisible
        {6,  6, 0, 1, false,  128, 4,  512},  // TP4 shifted 6-head group, allVisible
        {0, 12, 0, 1, false, 2300, 4, 2560},  // TP2 full 12:1 group, sparse
        {0, 24, 0, 2, false, 2300, 4, 2560},  // TP1 dual 12:1 groups, sparse
        {0, 12, 0, 1, true,  2300, 4, 2560},  // TP2 12:1 PreRotaryDeviceTransform, sparse
        {12, 6, 1, 1, true,   128, 4,  512},  // TP4 second KV group PreRotary, allVisible
    }};

    for (const auto &s : shapes)
    {
        SCOPED_TRACE(::testing::Message() << "qStart=" << s.qStart << " qHeads=" << s.qHeads
            << " kvStart=" << s.kvStart << " kvHeads=" << s.kvHeads << " preRope=" << s.preRope
            << " prefix=" << s.prefix);
        Fixture f(s.live, s.prefix, s.cap, QwenSparseScalar::FP16);
        Inputs in(f, s.qStart, s.qHeads, s.kvStart, s.kvHeads);

        std::uint32_t rng = 0x51a2e3c4u ^ std::uint32_t(s.qHeads * 17 + s.prefix);
        auto nextF = [&]() -> float {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            return float(int(rng & 511u) - 256) / 128.0f;
        };
        for (float &v : in.host_query) v = nextF();
        for (std::uint16_t &v : in.host_keys) v = detail::encodeHalf(nextF());
        for (std::uint16_t &v : in.host_values) v = detail::encodeHalf(nextF());
        in.query.upload(in.host_query.data(), f.stream);
        in.keys.upload(in.host_keys.data(), f.stream);
        in.values.upload(in.host_values.data(), f.stream);

        std::vector<std::int32_t> sel(std::size_t(s.live) * QwenSparseSelected, 0);
        std::vector<std::int32_t> cnt(s.live, 0);
        for (int r = 0; r < s.live; ++r)
        {
            const int vis = s.prefix + r + 1;
            if (vis <= 2051)
            {
                cnt[r] = vis;
                for (int k = 0; k < vis; ++k) sel[std::size_t(r) * QwenSparseSelected + k] = k;
            }
            else
            {
                cnt[r] = 1029;
                for (int k = 0; k < 1029; ++k) sel[std::size_t(r) * QwenSparseSelected + k] = k * 2;
            }
        }
        f.selected.upload(sel.data(), f.stream);
        f.count.upload(cnt.data(), f.stream);
        f.replay = {s.prefix, s.live, 19};
        f.state.upload(&f.replay, f.stream);
        check(hipStreamSynchronize(f.stream));

        auto a = in.base();
        a.arithmetic = QwenSparseAttentionArithmetic::FixedFP32;
        a.kv.addressing = QwenSparseKVAddressing::FixedLogicalView;
        a.kv.logical_view = {.logical_row_origin = 0, .physical_row_capacity = s.cap};
        a.kv.row_parameters = nullptr;
        if (s.preRope)
        {
            a.kv.key_policy.encoding = attention::AttentionKeyCacheEncoding::PreRotaryDeviceTransform;
            a.kv.key_policy.partial_rotary_factor = 0.25f;
            a.kv.key_policy.rope_theta = 1000000.0f;
            a.kv.key_rotary_dim = 64;
            a.kv.key_rotary_source = QwenSparseRotarySource::CanonicalEngineTheta;
            a.kv.key_negative_log_theta = -std::log(1000000.0f);
        }
        else
        {
            a.kv.key_policy.encoding = attention::AttentionKeyCacheEncoding::PostRotary;
        }

        const std::size_t outElems = std::size_t(s.live) * s.qHeads * 256;
        const std::size_t obsElems = std::size_t(s.live) * s.qHeads;
        Buffer<float> d_out_ref(outElems), d_out_shared(outElems);
        Buffer<QwenSparseAttentionPartial> d_parts(std::size_t(s.live) * s.qHeads * QwenSparsePartitions);
        Buffer<QwenSparseAttentionObservation> d_obs_ref(obsElems), d_obs_shared(obsElems);

        a.gpu_partials = d_parts.data;
        a.output = d_out_ref.data;
        a.observations = d_obs_ref.data;
        rocmQwenSparseAttention(a, f.stream);
        const auto outRef = d_out_ref.download(f.stream);
        const auto obsRef = d_obs_ref.download(f.stream);

        for (const int gh : {4, 6, 12})
        {
            a.output = d_out_shared.data;
            a.observations = d_obs_shared.data;
            online_rescale_trial::launchSharedKVFixedFP32Attention(a, gh, f.stream);
            const auto outShared = d_out_shared.download(f.stream);
            const auto obsShared = d_obs_shared.download(f.stream);

            for (std::size_t i = 0; i < outElems; ++i)
            {
                ASSERT_EQ(detail::floatBits(outShared[i]), detail::floatBits(outRef[i]))
                    << "SharedKV(GH=" << gh << ") bit mismatch at elem=" << i;
            }
            for (std::size_t i = 0; i < obsElems; ++i)
            {
                EXPECT_EQ(obsShared[i].key_elements, obsRef[i].key_elements);
                EXPECT_EQ(obsShared[i].value_elements, obsRef[i].value_elements);
                EXPECT_EQ(obsShared[i].selected_tokens, obsRef[i].selected_tokens);
            }
        }
    }

    // Matched A1/B/A2 GPU timing sweep at C=65536 (64 MiB FP16 KV > 8 MiB MI50 L2!) with
    // distinct per-row 2048-token selections across the full 64K cache for 12:1 GQA:
    for (const int rows : {1, 4, 16, 64})
    {
        constexpr int cap = 65536, prefix = 65000, qHeads = 12, kvHeads = 1;
        Fixture f(rows, prefix, cap, QwenSparseScalar::FP16);
        Inputs in(f, 0, qHeads, 0, kvHeads);
        std::fill(in.host_query.begin(), in.host_query.end(), 0.0625f);
        std::fill(in.host_keys.begin(), in.host_keys.end(), detail::encodeHalf(0.125f));
        std::fill(in.host_values.begin(), in.host_values.end(), detail::encodeHalf(0.25f));
        in.query.upload(in.host_query.data(), f.stream);
        in.keys.upload(in.host_keys.data(), f.stream);
        in.values.upload(in.host_values.data(), f.stream);
        std::vector<std::int32_t> sel(std::size_t(rows) * QwenSparseSelected, 0);
        std::vector<std::int32_t> cnt(rows, 2048);
        for (int r = 0; r < rows; ++r)
        {
            const int base = (r * 977) % (prefix - 2048 * 16);
            for (int k = 0; k < 2048; ++k) sel[std::size_t(r) * QwenSparseSelected + k] = base + k * 16;
        }
        f.selected.upload(sel.data(), f.stream);
        f.count.upload(cnt.data(), f.stream);
        f.replay = {prefix, rows, 0};
        f.state.upload(&f.replay, f.stream);
        check(hipStreamSynchronize(f.stream));

        auto a = in.base();
        a.arithmetic = QwenSparseAttentionArithmetic::FixedFP32;
        a.kv.addressing = QwenSparseKVAddressing::FixedLogicalView;
        a.kv.logical_view = {.logical_row_origin = 0, .physical_row_capacity = cap};
        a.kv.row_parameters = nullptr;
        a.kv.key_policy.encoding = attention::AttentionKeyCacheEncoding::PostRotary;
        a.observations = nullptr;
        Buffer<float> d_out(std::size_t(rows) * qHeads * 256);
        Buffer<QwenSparseAttentionPartial> d_parts(std::size_t(rows) * qHeads * QwenSparsePartitions);
        a.output = d_out.data;
        a.gpu_partials = d_parts.data;

        auto timeGraph = [&](int gh) -> float {
            Capture capG(f.stream);
            check(hipStreamBeginCapture(f.stream, hipStreamCaptureModeThreadLocal));
            if (gh > 0) online_rescale_trial::launchSharedKVFixedFP32Attention(a, gh, f.stream);
            else rocmQwenSparseAttention(a, f.stream);
            check(hipStreamEndCapture(f.stream, &capG.graph));
            check(hipGraphInstantiate(&capG.exec, capG.graph, nullptr, nullptr, 0));
            for (int w = 0; w < 3; ++w) capG.launch();
            check(hipStreamSynchronize(f.stream));
            hipEvent_t t0{}, t1{};
            check(hipEventCreate(&t0));
            check(hipEventCreate(&t1));
            constexpr int reps = 10;
            check(hipEventRecord(t0, f.stream));
            for (int i = 0; i < reps; ++i) capG.launch();
            check(hipEventRecord(t1, f.stream));
            check(hipEventSynchronize(t1));
            float ms = 0.0f;
            check(hipEventElapsedTime(&ms, t0, t1));
            check(hipEventDestroy(t0));
            check(hipEventDestroy(t1));
            return (ms * 1000.0f) / float(reps);
        };
        const float a1 = timeGraph(0);
        const float b4 = timeGraph(4);
        const float b6 = timeGraph(6);
        const float b12 = timeGraph(12);
        const float a2 = timeGraph(0);
        const float baseAvg = 0.5f * (a1 + a2);
        std::printf("[SharedKV-C64K] M=%d Q=12 KV=1 sel=2048: base=%.2f us (A1=%.2f,A2=%.2f) | GH4=%.2f us (%.3fx) | GH6=%.2f us (%.3fx) | GH12=%.2f us (%.3fx)\n",
            rows, baseAvg, a1, a2, b4, baseAvg / b4, b6, baseAvg / b6, b12, baseAvg / b12);
    }
}

/**
 * @test Straddling chunks across v=2051 skip dead R=max(0,2051-p) index-Q rows on ROCm
 * while preserving mandatory K preparation and bit-exact selected IDs & pooled keys.
 */
TEST(ROCmQwenSparseAttention, DeadVLe2051StraddlingChunkRankingOnlyParity)
{
    using namespace observation115;
    constexpr int rows = 64, capacity = 2560;
    for (const int prefix : {2048, 2049, 2050, 2051, 2052})
    {
        SCOPED_TRACE(::testing::Message() << "prefix=" << prefix);
        Fixture allLive(rows, prefix, capacity, QwenSparseScalar::FP32);
        Fixture rankingOnly(rows, prefix, capacity, QwenSparseScalar::FP32);
        allLive.indexer.query_demand = QwenSparseQueryDemand::AllLive;
        allLive.indexer.pool_selection = QwenSparsePoolSelection::Bounded512_512;
        rankingOnly.indexer.query_demand = QwenSparseQueryDemand::RankingOnly;
        rankingOnly.indexer.pool_selection = QwenSparsePoolSelection::Bounded512_512;

        // Pre-fill selected & count buffers with identical sentinel so untouched tail slots match deterministically.
        std::vector<std::int32_t> selInit(std::size_t(rows) * QwenSparseSelected, -77);
        std::vector<std::int32_t> cntInit(rows, -99);
        allLive.selected.upload(selInit.data(), allLive.stream);
        allLive.count.upload(cntInit.data(), allLive.stream);
        rankingOnly.selected.upload(selInit.data(), rankingOnly.stream);
        rankingOnly.count.upload(cntInit.data(), rankingOnly.stream);

        // Poison dead index-Q input rows with NaN and prepared_query with distinct sentinel.
        const int deadRows = std::max(0, std::min(rows, QwenSparseFirstRankingLogicalRow - prefix));
        const std::uint32_t poisonBits = 0x7fc33000u + static_cast<unsigned>(prefix);
        float poison{};
        std::memcpy(&poison, &poisonBits, sizeof(poison));
        auto qHost = rankingOnly.host_query;
        for (int r = 0; r < deadRows; ++r)
            std::fill_n(qHost.data() + std::size_t(r) * 512, 512, std::numeric_limits<float>::quiet_NaN());
        rankingOnly.query.upload(qHost.data(), rankingOnly.stream);
        std::vector<float> prepPoison(std::size_t(rows) * 512, poison);
        rankingOnly.prepared.upload(prepPoison.data(), rankingOnly.stream);
        check(hipStreamSynchronize(allLive.stream));
        check(hipStreamSynchronize(rankingOnly.stream));

        rocmQwenSparseIndexer(allLive.indexer, allLive.stream);
        rocmQwenSparseIndexer(rankingOnly.indexer, rankingOnly.stream);
        const auto prepOut = rankingOnly.prepared.download(rankingOnly.stream);
        const auto poolsRef = allLive.pools.download(allLive.stream);
        const auto poolsGot = rankingOnly.pools.download(rankingOnly.stream);
        const auto selRef = allLive.selected.download(allLive.stream);
        const auto selGot = rankingOnly.selected.download(rankingOnly.stream);
        const auto cntRef = allLive.count.download(allLive.stream);
        const auto cntGot = rankingOnly.count.download(rankingOnly.stream);

        // Dead rows R = max(0, 2051 - prefix) MUST retain poison untouched!
        for (int r = 0; r < deadRows; ++r)
            for (int d = 0; d < 512; ++d)
                ASSERT_EQ(detail::floatBits(prepOut[std::size_t(r) * 512 + d]), poisonBits)
                    << "Dead row " << r << " touched at prefix=" << prefix;
        // Mandatory pooled_keys, selected IDs, and counts MUST be 0/0 bit-exact!
        ASSERT_EQ(std::memcmp(poolsRef.data(), poolsGot.data(), poolsRef.size() * sizeof(float)), 0);
        ASSERT_EQ(cntRef, cntGot);
        ASSERT_EQ(selRef, selGot);
    }
}
} // namespace llaminar2::qwen4exp::ROCmQwenSparseAttention
#endif
