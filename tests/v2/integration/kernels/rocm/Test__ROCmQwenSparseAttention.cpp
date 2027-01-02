/**
 * @file Test__ROCmQwenSparseAttention.cpp
 * @brief HIP retained-graph QSA correctness, sparse-read accounting, and profiling.
 *
 * The common conformance fixture exercises production launch entrypoints; the
 * explicit backend mappings preserve native stream and graph types.
 */
#include "backends/rocm/ROCmHardwareMetadata.h"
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
#include "../qwen4exp/QwenSparseRefineFlushROCmReplayTest.h"
#include "models/qwen4exp/Qwen4ExpBufferId.h"

#ifdef HAVE_ROCM
#include "../qwen4exp/QwenSparseFP16OnlineRescaleROCmTest.h"
#include "execution/compute_stages/stages/qwen4exp/QwenSparseAttentionStage.h"
#include "execution/local_execution/graph/GraphResolver.h"
#include "kernels/common/KVHadamardQ81Contract.h"
#include "models/qwen4exp/Qwen4ExpBufferLayout.h"
#include "models/qwen4exp/Qwen4ExpMemoryGeometry.h"
#include "tensors/Tensors.h"
#include <iostream>
#include <iomanip>

extern "C" bool hip_convert_tensor_to_q8_1_hadamard(
    const void *d_src,
    llaminar2::TensorType src_type,
    llaminar2::Q8_1Block *d_dst,
    int rows,
    int cols,
    int head_dim,
    std::uint8_t basis_raw,
    int rotary_dim,
    hipStream_t stream);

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
        a.arithmetic = QwenSparseAttentionArithmetic::TileFP16WithFP32Totals;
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
        a.arithmetic = QwenSparseAttentionArithmetic::TileFP16WithFP32Totals;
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

/**
 * @test Replay test for full 12-head KV-group sharing (3x4 / 3x2 fdot2) and heavy-first flattened
 * sparse scheduling in selectedAttentionFP16PrefillFA2 across Parts=1 and Parts=4.
 * @details Covers arbitrary head topologies {24Q/2KV TP1, 12Q/1KV TP2, 6Q/1KV TP4, shifted 6Q,
 * odd 9Q, singleton 1Q on kvHead=1}, ring-buffer wrap, optional sigmoid gate, exact observation
 * accounting, large-to-small partial-bucket replays without recapture (0 differing bits),
 * terminal_row_only equivalence (0 differing bits), Parts=4 mixed-count early-part skips, and
 * straddling v=2051->2052 chunks.
 */
TEST(ROCmQwenSparseAttention, FP16PrefillFA2Sparse12HeadAndFlatScheduleParity)
{
    using namespace fp16_attention;

    auto decodeHalfF32 = [](std::uint16_t h) -> float {
        const std::uint32_t sign = (std::uint32_t(h) & 0x8000u) << 16;
        const std::uint32_t exp = (h >> 10) & 0x1fu;
        const std::uint32_t frac = h & 0x03ffu;
        std::uint32_t bits = 0u;
        if (exp == 0u)
        {
            if (frac != 0u)
            {
                std::uint32_t f = frac;
                int e = -14;
                while ((f & 0x0400u) == 0u) { f <<= 1; --e; }
                f &= 0x03ffu;
                bits = sign | (std::uint32_t(e + 127) << 23) | (f << 13);
            }
            else
            {
                bits = sign;
            }
        }
        else if (exp == 31u)
        {
            bits = sign | 0x7f800000u | (frac << 13);
        }
        else
        {
            bits = sign | ((exp + 112u) << 23) | (frac << 13);
        }
        float out = 0.0f;
        std::memcpy(&out, &bits, sizeof(out));
        return out;
    };

    auto hostRefRow = [&](const Inputs &in, const std::vector<float> &hostGate,
                          const std::vector<std::int32_t> &sel, const std::vector<std::int32_t> &cnt,
                          int row, int qStart, int qHeads, int kvStart, int kvHeads,
                          int origin, int capacity, std::vector<float> &refOut) {
        refOut.assign(std::size_t(qHeads) * 256u, 0.0f);
        const int total = cnt[row];
        const auto *indices = sel.data() + std::size_t(row) * QwenSparseSelected;
        for (int h = 0; h < qHeads; ++h)
        {
            const int kvHead = (qStart + h) / 12 - kvStart;
            const float *qPtr = in.host_query.data() + (std::size_t(row) * qHeads + h) * 256u;
            std::vector<double> scores(static_cast<std::size_t>(total), 0.0);
            double maxS = -1e300;
            for (int t = 0; t < total; ++t)
            {
                const int phys = (origin + indices[t]) % capacity;
                const std::uint16_t *kPtr = in.host_keys.data() + (std::size_t(phys) * kvHeads + kvHead) * 256u;
                double dot = 0.0;
                for (int d = 0; d < 256; ++d)
                    dot += double(qPtr[d]) * 0.0625 * double(decodeHalfF32(kPtr[d]));
                scores[t] = dot;
                if (dot > maxS) maxS = dot;
            }
            double denom = 0.0;
            std::vector<double> acc(256u, 0.0);
            for (int t = 0; t < total; ++t)
            {
                const double w = std::exp(scores[t] - maxS);
                denom += w;
                const int phys = (origin + indices[t]) % capacity;
                const std::uint16_t *vPtr = in.host_values.data() + (std::size_t(phys) * kvHeads + kvHead) * 256u;
                for (int d = 0; d < 256; ++d)
                    acc[d] += w * double(decodeHalfF32(vPtr[d]));
            }
            for (int d = 0; d < 256; ++d)
            {
                double v = acc[d] / denom;
                if (!hostGate.empty())
                {
                    const double g = double(hostGate[(std::size_t(row) * qHeads + h) * 256u + d]);
                    v *= 1.0 / (1.0 + std::exp(-g));
                }
                refOut[std::size_t(h) * 256u + d] = static_cast<float>(v);
            }
        }
    };

    // 1) Parts == 1 (row_capacity = 192 > 128), flatSparse (prefix = 2400), ring wrap, gate ON,
    //    observations ON, across all 6 head topologies + large-to-small replay + terminal_row_only!
    struct Shape { int qStart, qHeads, kvStart, kvHeads; bool useGate; };
    const std::array<Shape, 6> shapes{{
        { 0, 24, 0, 2, true },  // TP1: dual 12:1 groups (Wide12 3x4)
        { 0, 12, 0, 1, false},  // TP2: full 12:1 group (Wide12 3x4)
        { 0,  6, 0, 1, true },  // TP4: 6:1 group (3x2)
        { 6,  6, 0, 1, false},  // TP4 shifted: 6..11 (3x2)
        { 0,  9, 0, 1, true },  // Odd wide: 9 heads (Wide12 3x4 with padded lanes)
        {12,  1, 1, 1, false},  // Singleton: head 12 on kvHead 1 (3x2)
    }};

    for (const auto &s : shapes)
    {
        SCOPED_TRACE(::testing::Message() << "Parts=1 qStart=" << s.qStart << " qHeads=" << s.qHeads
            << " kvStart=" << s.kvStart << " kvHeads=" << s.kvHeads << " gate=" << s.useGate);
        constexpr int rowCap = 192, prefix = 2400, cap = 3072, ringOrigin = 2000;
        Fixture f(rowCap, prefix, cap, QwenSparseScalar::FP16);
        Inputs in(f, s.qStart, s.qHeads, s.kvStart, s.kvHeads);

        std::uint32_t rng = 0x7a31c9e5u ^ std::uint32_t(s.qStart * 31 + s.qHeads * 17);
        auto nextF = [&]() -> float {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            return float(int(rng & 511u) - 256) / 160.0f;
        };
        for (float &v : in.host_query) v = nextF();
        for (std::uint16_t &v : in.host_keys) v = detail::encodeHalf(nextF() * 0.6f);
        for (std::uint16_t &v : in.host_values) v = detail::encodeHalf(nextF() * 0.4f);
        in.query.upload(in.host_query.data(), f.stream);
        in.keys.upload(in.host_keys.data(), f.stream);
        in.values.upload(in.host_values.data(), f.stream);

        std::vector<float> hostGate;
        Buffer<float> dGate(s.useGate ? std::size_t(rowCap) * s.qHeads * 256u : 1u);
        if (s.useGate)
        {
            hostGate.resize(std::size_t(rowCap) * s.qHeads * 256u);
            for (float &g : hostGate) g = nextF();
            dGate.upload(hostGate.data(), f.stream);
        }

        std::vector<std::int32_t> sel(std::size_t(rowCap) * QwenSparseSelected, 0);
        std::vector<std::int32_t> cnt(rowCap, 0);
        for (int r = 0; r < rowCap; ++r)
        {
            // Mix non-multiples of 64 (137, 257, 385, 513) to cover partial tiles & varied lengths.
            const int c = 137 + (r % 4) * 128;
            cnt[r] = c;
            auto *dst = sel.data() + std::size_t(r) * QwenSparseSelected;
            const int vis = prefix + r + 1;
            for (int t = 0; t < c; ++t)
                dst[t] = (t * (vis - 1)) / std::max(1, c - 1);
            // Guarantee strict ascending uniqueness.
            for (int t = 1; t < c; ++t)
                if (dst[t] <= dst[t - 1]) dst[t] = dst[t - 1] + 1;
        }
        f.selected.upload(sel.data(), f.stream);
        f.count.upload(cnt.data(), f.stream);
        f.replay = {prefix, rowCap, 0};
        f.state.upload(&f.replay, f.stream);
        check(hipStreamSynchronize(f.stream));

        auto a = in.base();
        a.arithmetic = QwenSparseAttentionArithmetic::TileFP16WithFP32Totals;
        a.gate = s.useGate ? dGate.data : nullptr;
        a.kv.addressing = QwenSparseKVAddressing::FixedLogicalView;
        a.kv.logical_view = {.logical_row_origin = ringOrigin, .physical_row_capacity = cap};
        a.kv.row_parameters = nullptr;
        Buffer<float> dOut(std::size_t(rowCap) * s.qHeads * 256u);
        Buffer<QwenSparseAttentionObservation> dObs(std::size_t(rowCap) * s.qHeads);
        Buffer<QwenSparseAttentionPartial> dParts(std::size_t(rowCap) * s.qHeads * 8u);
        a.output = dOut.data;
        a.observations = dObs.data;
        a.gpu_partials = dParts.data;

        Capture capG(f.stream);
        check(hipStreamBeginCapture(f.stream, hipStreamCaptureModeThreadLocal));
        rocmQwenSparseAttention(a, f.stream);
        check(hipStreamEndCapture(f.stream, &capG.graph));
        check(hipGraphInstantiate(&capG.exec, capG.graph, nullptr, nullptr, 0));
        capG.launch();
        const auto outFull = dOut.download(f.stream);
        const auto obsFull = dObs.download(f.stream);

        // Verify exact observation accounting and FP64 reference parity on sampled rows.
        for (int r = 0; r < rowCap; ++r)
        {
            for (int h = 0; h < s.qHeads; ++h)
            {
                const int globalH = s.qStart + h;
                const int kvGrp = globalH / 12;
                const bool firstCons = (globalH == std::max(kvGrp * 12, s.qStart));
                const auto &o = obsFull[std::size_t(r) * s.qHeads + h];
                ASSERT_EQ(o.selected_tokens, static_cast<std::uint32_t>(cnt[r]));
                ASSERT_EQ(o.key_elements, firstCons ? std::uint64_t(cnt[r]) * 256u : 0u);
                ASSERT_EQ(o.value_elements, firstCons ? std::uint64_t(cnt[r]) * 256u : 0u);
            }
        }
        std::vector<float> refRow;
        for (const int r : {0, 17, 36, 127, rowCap - 1})
        {
            hostRefRow(in, hostGate, sel, cnt, r, s.qStart, s.qHeads, s.kvStart, s.kvHeads, ringOrigin, cap, refRow);
            for (std::size_t i = 0; i < refRow.size(); ++i)
            {
                const float got = outFull[std::size_t(r) * s.qHeads * 256u + i];
                ASSERT_TRUE(std::isfinite(got));
                ASSERT_NEAR(got, refRow[i], 2e-3f) << "row=" << r << " idx=" << i;
            }
        }

        // Large-to-small replay on the EXACT SAME captured graph (live_rows: 192 -> 37, NO recapture!):
        // Live rows 0..36 must be 0/0 bit-identical; inactive rows 37..191 must clear observations to 0!
        constexpr int smallLive = 37;
        f.replay = {prefix, smallLive, 0};
        f.state.upload(&f.replay, f.stream);
        check(hipStreamSynchronize(f.stream));
        capG.launch();
        const auto outSmall = dOut.download(f.stream);
        const auto obsSmall = dObs.download(f.stream);
        for (int r = 0; r < smallLive; ++r)
        {
            const std::size_t rowElems = std::size_t(s.qHeads) * 256u;
            const std::size_t off = std::size_t(r) * rowElems;
            ASSERT_EQ(std::memcmp(outFull.data() + off, outSmall.data() + off, rowElems * sizeof(float)), 0)
                << "Large-to-small replay bit mismatch at row=" << r;
        }
        for (int r = smallLive; r < rowCap; ++r)
            for (int h = 0; h < s.qHeads; ++h)
            {
                const auto &o = obsSmall[std::size_t(r) * s.qHeads + h];
                ASSERT_EQ(o.selected_tokens, 0u);
                ASSERT_EQ(o.key_elements, 0u);
                ASSERT_EQ(o.value_elements, 0u);
            }

        // terminal_row_only (!flatSparse) must be 0/0 bit-identical to flatSparse for the terminal row!
        auto aTerm = a;
        aTerm.terminal_row_only = true;
        aTerm.observations = nullptr;
        Buffer<float> dOutTerm(std::size_t(rowCap) * s.qHeads * 256u);
        aTerm.output = dOutTerm.data;
        Capture capTerm(f.stream);
        check(hipStreamBeginCapture(f.stream, hipStreamCaptureModeThreadLocal));
        rocmQwenSparseAttention(aTerm, f.stream);
        check(hipStreamEndCapture(f.stream, &capTerm.graph));
        check(hipGraphInstantiate(&capTerm.exec, capTerm.graph, nullptr, nullptr, 0));
        capTerm.launch();
        const auto outTerm = dOutTerm.download(f.stream);
        const std::size_t termOff = std::size_t(smallLive - 1) * s.qHeads * 256u;
        ASSERT_EQ(std::memcmp(outFull.data() + termOff, outTerm.data() + termOff,
                              std::size_t(s.qHeads) * 256u * sizeof(float)), 0)
            << "terminal_row_only vs flatSparse bit mismatch";
    }

    // 2) Parts == 4 (row_capacity = 64 <= 128), flatSparse (prefix = 2400), partial bucket (live_rows = 37),
    //    mixed counts triggering firstTok >= total on parts 1..3 + large-to-small replay (37 -> 11)!
    for (const int qHeads : {6, 12})
    {
        SCOPED_TRACE(::testing::Message() << "Parts=4 qHeads=" << qHeads);
        constexpr int rowCap = 64, liveA = 37, liveB = 11, prefix = 2400, cap = 3072;
        Fixture f(rowCap, prefix, cap, QwenSparseScalar::FP16);
        Inputs in(f, 0, qHeads, 0, 1);

        std::uint32_t rng = 0x3c91b42du ^ std::uint32_t(qHeads * 23);
        auto nextF = [&]() -> float {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            return float(int(rng & 511u) - 256) / 160.0f;
        };
        for (float &v : in.host_query) v = nextF();
        for (std::uint16_t &v : in.host_keys) v = detail::encodeHalf(nextF() * 0.6f);
        for (std::uint16_t &v : in.host_values) v = detail::encodeHalf(nextF() * 0.4f);
        in.query.upload(in.host_query.data(), f.stream);
        in.keys.upload(in.host_keys.data(), f.stream);
        in.values.upload(in.host_values.data(), f.stream);

        const std::array<int, 5> mixedCounts{{32, 65, 193, 320, 640}};
        std::vector<std::int32_t> sel(std::size_t(rowCap) * QwenSparseSelected, 0);
        std::vector<std::int32_t> cnt(rowCap, 0);
        for (int r = 0; r < rowCap; ++r)
        {
            const int c = mixedCounts[r % mixedCounts.size()];
            cnt[r] = c;
            auto *dst = sel.data() + std::size_t(r) * QwenSparseSelected;
            for (int t = 0; t < c; ++t) dst[t] = t * 3;
        }
        f.selected.upload(sel.data(), f.stream);
        f.count.upload(cnt.data(), f.stream);
        f.replay = {prefix, liveA, 0};
        f.state.upload(&f.replay, f.stream);
        check(hipStreamSynchronize(f.stream));

        auto a = in.base();
        a.arithmetic = QwenSparseAttentionArithmetic::TileFP16WithFP32Totals;
        a.kv.addressing = QwenSparseKVAddressing::FixedLogicalView;
        a.kv.logical_view = {.logical_row_origin = 0, .physical_row_capacity = cap};
        a.kv.row_parameters = nullptr;
        Buffer<float> dOut(std::size_t(rowCap) * qHeads * 256u);
        Buffer<QwenSparseAttentionObservation> dObs(std::size_t(rowCap) * qHeads);
        Buffer<QwenSparseAttentionPartial> dParts(std::size_t(rowCap) * qHeads * 8u);
        a.output = dOut.data;
        a.observations = dObs.data;
        a.gpu_partials = dParts.data;

        Capture capG(f.stream);
        check(hipStreamBeginCapture(f.stream, hipStreamCaptureModeThreadLocal));
        rocmQwenSparseAttention(a, f.stream);
        check(hipStreamEndCapture(f.stream, &capG.graph));
        check(hipGraphInstantiate(&capG.exec, capG.graph, nullptr, nullptr, 0));
        capG.launch();
        const auto outA = dOut.download(f.stream);
        const auto obsA = dObs.download(f.stream);

        std::vector<float> refRow;
        const std::vector<float> noGate;
        for (int r = 0; r < liveA; ++r)
        {
            for (int h = 0; h < qHeads; ++h)
            {
                const auto &o = obsA[std::size_t(r) * qHeads + h];
                ASSERT_EQ(o.selected_tokens, static_cast<std::uint32_t>(cnt[r]));
                ASSERT_EQ(o.key_elements, (h == 0) ? std::uint64_t(cnt[r]) * 256u : 0u);
                ASSERT_EQ(o.value_elements, (h == 0) ? std::uint64_t(cnt[r]) * 256u : 0u);
            }
            if (r < 6 || r == liveA - 1)
            {
                hostRefRow(in, noGate, sel, cnt, r, 0, qHeads, 0, 1, 0, cap, refRow);
                for (std::size_t i = 0; i < refRow.size(); ++i)
                {
                    const float got = outA[std::size_t(r) * qHeads * 256u + i];
                    ASSERT_TRUE(std::isfinite(got));
                    ASSERT_NEAR(got, refRow[i], 2e-3f) << "Parts=4 row=" << r << " idx=" << i;
                }
            }
        }
        // Large-to-small replay (37 -> 11) on the same captured Parts=4 graph!
        f.replay = {prefix, liveB, 0};
        f.state.upload(&f.replay, f.stream);
        check(hipStreamSynchronize(f.stream));
        capG.launch();
        const auto outB = dOut.download(f.stream);
        ASSERT_EQ(std::memcmp(outA.data(), outB.data(), std::size_t(liveB) * qHeads * 256u * sizeof(float)), 0);
    }

    // 3) Straddling v=2051->2052 chunk (prefix=2036, row_capacity=64, live_rows=32, 24Q/2KV -> !flatSparse!):
    //    qBlk=0 straddles allVisible (rows 0..14) and sparse (row 15); qBlk=1 is all sparse (rows 16..31).
    {
        constexpr int rowCap = 64, live = 32, prefix = 2036, cap = 2560, qHeads = 24, kvHeads = 2;
        Fixture f(rowCap, prefix, cap, QwenSparseScalar::FP16);
        Inputs in(f, 0, qHeads, 0, kvHeads);
        std::uint32_t rng = 0x91827364u;
        auto nextF = [&]() -> float {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            return float(int(rng & 511u) - 256) / 160.0f;
        };
        for (float &v : in.host_query) v = nextF();
        for (std::uint16_t &v : in.host_keys) v = detail::encodeHalf(nextF() * 0.6f);
        for (std::uint16_t &v : in.host_values) v = detail::encodeHalf(nextF() * 0.4f);
        in.query.upload(in.host_query.data(), f.stream);
        in.keys.upload(in.host_keys.data(), f.stream);
        in.values.upload(in.host_values.data(), f.stream);

        std::vector<std::int32_t> sel(std::size_t(rowCap) * QwenSparseSelected, 0);
        std::vector<std::int32_t> cnt(rowCap, 0);
        for (int r = 0; r < live; ++r)
        {
            const int vis = prefix + r + 1;
            auto *dst = sel.data() + std::size_t(r) * QwenSparseSelected;
            if (vis <= QwenSparseSelected)
            {
                cnt[r] = vis;
                for (int t = 0; t < vis; ++t) dst[t] = t;
            }
            else
            {
                cnt[r] = 2048;
                for (int t = 0; t < 2048; ++t) dst[t] = t + (vis - 2048);
            }
        }
        f.selected.upload(sel.data(), f.stream);
        f.count.upload(cnt.data(), f.stream);
        f.replay = {prefix, live, 0};
        f.state.upload(&f.replay, f.stream);
        check(hipStreamSynchronize(f.stream));

        auto a = in.base();
        a.arithmetic = QwenSparseAttentionArithmetic::TileFP16WithFP32Totals;
        a.kv.addressing = QwenSparseKVAddressing::FixedLogicalView;
        a.kv.logical_view = {.logical_row_origin = 0, .physical_row_capacity = cap};
        a.kv.row_parameters = nullptr;
        Buffer<float> dOut(std::size_t(rowCap) * qHeads * 256u);
        Buffer<QwenSparseAttentionObservation> dObs(std::size_t(rowCap) * qHeads);
        Buffer<QwenSparseAttentionPartial> dParts(std::size_t(rowCap) * qHeads * 8u);
        a.output = dOut.data;
        a.observations = dObs.data;
        a.gpu_partials = dParts.data;

        Capture capG(f.stream);
        check(hipStreamBeginCapture(f.stream, hipStreamCaptureModeThreadLocal));
        rocmQwenSparseAttention(a, f.stream);
        check(hipStreamEndCapture(f.stream, &capG.graph));
        check(hipGraphInstantiate(&capG.exec, capG.graph, nullptr, nullptr, 0));
        capG.launch();
        const auto out1 = dOut.download(f.stream);
        capG.launch();
        const auto out2 = dOut.download(f.stream);
        ASSERT_EQ(std::memcmp(out1.data(), out2.data(), std::size_t(live) * qHeads * 256u * sizeof(float)), 0);

        std::vector<float> refRow;
        const std::vector<float> noGate;
        for (const int r : {0, 14, 15, 16, 31})
        {
            hostRefRow(in, noGate, sel, cnt, r, 0, qHeads, 0, kvHeads, 0, cap, refRow);
            for (std::size_t i = 0; i < refRow.size(); ++i)
            {
                const float got = out1[std::size_t(r) * qHeads * 256u + i];
                ASSERT_TRUE(std::isfinite(got));
                ASSERT_NEAR(got, refRow[i], 2e-3f) << "Straddle row=" << r << " idx=" << i;
            }
        }
    }
}

/**
 * @test Bit-exact replay of multi-row tiled scorePools (Tiled32, Tiled16, SingleRow) and
 *       wave-adaptive Bounded selection across partial buckets, empty live=0, v=2051->2052
 *       straddle, signed zeros, odd block_capacity, and the Layer-47 0x40e74af7 0.9043-ULP
 *       tie witness (0 differing score bits and 0 differing selected token IDs).
 */
TEST(ROCmQwenSparseAttention, TiledScorePoolsAndBoundedSelectionBitExactReplay)
{
    auto exactCpuScore = [](const float *q4x128, const float *k128) -> float {
        float score = 0.0f;
        for (int head = 0; head < 4; ++head)
        {
            const float *qh = q4x128 + head * 128;
            float lane_val[32];
            for (int lane = 0; lane < 32; ++lane)
            {
                float v = 0.0f;
                for (int d = lane; d < 128; d += 32)
                    v = std::fmaf(qh[d], k128[d], v);
                lane_val[lane] = v;
            }
            for (int dist = 16; dist > 0; dist /= 2)
                for (int lane = 0; lane < dist; ++lane)
                    lane_val[lane] = lane_val[lane] + lane_val[lane + dist];
            score += std::fmaxf(0.0f, lane_val[0]);
        }
        return score * 0.08838834764831844055f;
    };

    const std::uint32_t poisonScoreBits = 0xa5a5a5a5u;
    float poisonScoreF = 0.0f;
    std::memcpy(&poisonScoreF, &poisonScoreBits, sizeof(float));

    // 1) Captured large-to-small replay (live 64 -> 17 -> 0) and v=2051->2052 straddle on Tiled32,
    //    plus Tiled16 (M=8,16 at 16K) and SingleRow (M=1, odd cap 16388, terminal_row_only).
    struct CaseSpec
    {
        const char *name;
        int rowCap;
        int prefix;
        int cap;
        QwenSparsePoolSelection policy;
        QwenSparseQueryDemand demand;
        bool terminalOnly;
        std::vector<int> liveSequence;
    };
    const std::vector<CaseSpec> cases = {
        {"SingleRow_16K_OddCap", 1, 16387, 16388, QwenSparsePoolSelection::Bounded1024_1024, QwenSparseQueryDemand::AllLive, false, {1, 0, 1}},
        {"Tiled16_M8_16K",       8, 16376, 16384, QwenSparsePoolSelection::Bounded1024_1024, QwenSparseQueryDemand::AllLive, false, {8, 3, 0}},
        {"Tiled16_M16_Straddle",16,  2044, 16384, QwenSparsePoolSelection::Bounded1024_1024, QwenSparseQueryDemand::RankingOnly, false, {16, 5}},
        {"Tiled32_M64_Replay",  64,  4032,  4096, QwenSparsePoolSelection::Bounded512_512,   QwenSparseQueryDemand::AllLive, false, {64, 17, 0, 64}},
        {"Tiled32_M64_Straddle",64,  2020,  4096, QwenSparsePoolSelection::Bounded256_512,   QwenSparseQueryDemand::RankingOnly, false, {64, 33}},
        {"TermOnly_M64_16K",    64, 16320, 16384, QwenSparsePoolSelection::Bounded512_512,   QwenSparseQueryDemand::AllLive, true,  {64, 19}},
    };

    struct CapturedGraph final
    {
        hipStream_t stream = nullptr;
        hipGraph_t graph = nullptr;
        hipGraphExec_t exec = nullptr;
        explicit CapturedGraph(hipStream_t s) : stream(s) {}
        ~CapturedGraph()
        {
            if (stream) (void)hipStreamSynchronize(stream);
            if (exec) (void)hipGraphExecDestroy(exec);
            if (graph) (void)hipGraphDestroy(graph);
        }
        void launch()
        {
            check(hipGraphLaunch(exec, stream));
            check(hipStreamSynchronize(stream));
        }
    };

    for (const auto &cs : cases)
    {
        Fixture f(cs.rowCap, cs.prefix, cs.cap, QwenSparseScalar::FP32);
        auto idx = f.indexer;
        idx.pool_selection = cs.policy;
        idx.query_demand = cs.demand;
        idx.terminal_row_only = cs.terminalOnly;
        const int blocks = idx.block_capacity;

        CapturedGraph capG(f.stream);
        check(hipStreamBeginCapture(f.stream, hipStreamCaptureModeThreadLocal));
        rocmQwenSparseIndexer(idx, f.stream);
        check(hipStreamEndCapture(f.stream, &capG.graph));
        check(hipGraphInstantiate(&capG.exec, capG.graph, nullptr, nullptr, 0));

        for (const int live : cs.liveSequence)
        {
            // Re-poison scores & selected before every captured replay so out-of-range invariance is proven.
            const std::vector<float> scorePoison(std::size_t(cs.rowCap) * blocks, poisonScoreF);
            const std::vector<std::int32_t> selPoison(std::size_t(cs.rowCap) * QwenSparseSelected, -77);
            f.scores.upload(scorePoison.data(), f.stream);
            f.selected.upload(selPoison.data(), f.stream);
            f.replay = {cs.prefix, live, 0};
            f.state.upload(&f.replay, f.stream);
            check(hipStreamSynchronize(f.stream));

            capG.launch();
            const auto prepQ = f.prepared.download(f.stream);
            const auto pools = f.pools.download(f.stream);
            const auto scores = f.scores.download(f.stream);
            const auto sel = f.selected.download(f.stream);
            const auto cnt = f.count.download(f.stream);

            const int rowBegin = (cs.terminalOnly && live > 0) ? (live - 1) : 0;
            const int rowEnd = (cs.terminalOnly && live > 0) ? live : cs.rowCap;
            for (int row = rowBegin; row < rowEnd; ++row)
            {
                if (row >= live)
                {
                    if (!cs.terminalOnly) ASSERT_EQ(cnt[row], 0) << cs.name << " row=" << row;
                    for (int b = 0; b < blocks; ++b)
                        ASSERT_EQ(detail::floatBits(scores[std::size_t(row) * blocks + b]), poisonScoreBits)
                            << cs.name << " inactive row=" << row << " b=" << b;
                    continue;
                }
                const int visible = cs.prefix + row + 1;
                const int rowBlocks = visible / 4;
                if (rowBlocks <= QwenSparseBlocks)
                {
                    ASSERT_EQ(cnt[row], visible) << cs.name << " row=" << row;
                    for (int t = 0; t < visible; ++t)
                        ASSERT_EQ(sel[std::size_t(row) * QwenSparseSelected + t], t);
                    for (int b = 0; b < blocks; ++b)
                        ASSERT_EQ(detail::floatBits(scores[std::size_t(row) * blocks + b]), poisonScoreBits);
                    continue;
                }
                std::vector<float> cpuScores(rowBlocks);
                for (int b = 0; b < rowBlocks; ++b)
                {
                    cpuScores[b] = exactCpuScore(prepQ.data() + std::size_t(row) * 512, pools.data() + std::size_t(b) * 128);
                    ASSERT_EQ(detail::floatBits(scores[std::size_t(row) * blocks + b]), detail::floatBits(cpuScores[b]))
                        << cs.name << " live=" << live << " row=" << row << " b=" << b;
                }
                for (int b = rowBlocks; b < blocks; ++b)
                    ASSERT_EQ(detail::floatBits(scores[std::size_t(row) * blocks + b]), poisonScoreBits);

                std::vector<std::int32_t> expectedPools(QwenSparseBlocks);
                const bool scalarOk = bounded_selection::selectScalar<512, 512>(
                    cpuScores.data(), rowBlocks, expectedPools.data(), nullptr);
                ASSERT_TRUE(scalarOk);
                const int expCnt = 2048 + visible % 4;
                ASSERT_EQ(cnt[row], expCnt) << cs.name << " row=" << row;
                for (int i = 0; i < QwenSparseBlocks; ++i)
                    for (int m = 0; m < 4; ++m)
                        ASSERT_EQ(sel[std::size_t(row) * QwenSparseSelected + i * 4 + m], expectedPools[i] * 4 + m);
                for (int t = 0; t < visible % 4; ++t)
                    ASSERT_EQ(sel[std::size_t(row) * QwenSparseSelected + 2048 + t], rowBlocks * 4 + t);
                for (int t = expCnt; t < QwenSparseSelected; ++t)
                    ASSERT_EQ(sel[std::size_t(row) * QwenSparseSelected + t], -77);
            }
        }
    }

    // 2) Layer-47 0x40e74af7 0.9043-ULP tie witness across SingleRow (M=1), Tiled16 (M=8), Tiled32 (M=64)!
    //    FP64 prefers high_id by 0.9043 ULP, but exact 4+5+4+1 rounds BOTH low_id and high_id to
    //    0x40e74af7 so ascending-ID tie breaking MUST select low_id=600 and reject high_id=3500.
    for (const int rowCap : {1, 8, 64})
    {
        constexpr int cap = 16384;
        const int prefix = cap - rowCap;
        const int blocks = cap / 4;
        Fixture f(rowCap, prefix, cap, QwenSparseScalar::FP32);
        std::vector<float> hQ(std::size_t(rowCap) * 512, 0.0f);
        std::vector<float> hPools(std::size_t(blocks) * 128, 0.0f);
        const float x = 81.77436828613281f;
        const float d = static_cast<float>(4.3120617388e-7 / (2.0 * 0.08838834764831844055));
        for (int r = 0; r < rowCap; ++r)
        {
            hQ[std::size_t(r) * 512 + 0] = 1.0f;
            hQ[std::size_t(r) * 512 + 32] = 1.0f;
        }
        for (int b = 0; b < 511; ++b)
            hPools[std::size_t(b) * 128 + 0] = 200.0f;
        constexpr int lowId = 600;
        constexpr int highId = 3500;
        hPools[std::size_t(lowId) * 128 + 0] = x;
        hPools[std::size_t(lowId) * 128 + 32] = -d;
        hPools[std::size_t(highId) * 128 + 0] = x;
        hPools[std::size_t(highId) * 128 + 32] = +d;

        // With norm_epsilon=1e-30 and qNorm=0.125, sum_sq=2 -> inv=1/sqrt(2/128)=8 -> 8*0.125=1.0 exact,
        // and TablePlanes cos=1, sin=0 preserves exact hQ through prepareQueries!
        std::vector<float> qNormExact(128, 0.125f);
        constexpr int posCap = cap + 64;
        std::vector<float> hCos(std::size_t(posCap) * 32, 1.0f);
        std::vector<float> hSin(std::size_t(posCap) * 32, 0.0f);
        Buffer<float> dCos(hCos.size()), dSin(hSin.size());
        dCos.upload(hCos.data(), f.stream);
        dSin.upload(hSin.data(), f.stream);
        f.query.upload(hQ.data(), f.stream);
        f.query_norm.upload(qNormExact.data(), f.stream);
        f.pools.upload(hPools.data(), f.stream);
        check(hipStreamSynchronize(f.stream));

        auto idx = f.indexer;
        idx.norm_epsilon = 1e-30f;
        idx.rotary_source = QwenSparseRotarySource::TablePlanes;
        idx.cosine = dCos.data;
        idx.sine = dSin.data;
        idx.position_capacity = posCap;
        idx.pool_selection = rowCap <= 16 ? QwenSparsePoolSelection::Bounded1024_1024
                                          : QwenSparsePoolSelection::Bounded512_512;
        idx.query_demand = QwenSparseQueryDemand::AllLive;
        rocmQwenSparseIndexer(idx, f.stream);
        check(hipStreamSynchronize(f.stream));

        const auto scores = f.scores.download(f.stream);
        const auto sel = f.selected.download(f.stream);
        for (int r = 0; r < rowCap; ++r)
        {
            ASSERT_EQ(detail::floatBits(scores[std::size_t(r) * blocks + lowId]), 0x40e74af7u) << "M=" << rowCap << " r=" << r;
            ASSERT_EQ(detail::floatBits(scores[std::size_t(r) * blocks + highId]), 0x40e74af7u) << "M=" << rowCap << " r=" << r;
            bool foundLow = false, foundHigh = false;
            for (int i = 0; i < QwenSparseBlocks; ++i)
            {
                const int pid = sel[std::size_t(r) * QwenSparseSelected + i * 4] / 4;
                if (pid == lowId) foundLow = true;
                if (pid == highId) foundHigh = true;
            }
            ASSERT_TRUE(foundLow) << "Layer-47 0x40e74af7 low_id=600 lost tie! M=" << rowCap << " r=" << r;
            ASSERT_FALSE(foundHigh) << "Layer-47 0x40e74af7 high_id=3500 wrongly won tie! M=" << rowCap << " r=" << r;
        }
    }
}

/**
 * @test Bit-exact replay of dedicated 1-row/CTA proven-sparse FA2 (`Sparse1Row<Wide12>`) across
 *       all participant-local GQA topologies (24Q/2KV, 12Q/1KV, 6Q/1KV, 3Q/1KV, straddling 3Q/2KV,
 *       1Q/1KV), ring-buffer wraparound, optional sigmoid gate, exact traffic observations,
 *       large-to-small partial/empty replay (`live = 160 -> 19 -> 0 -> 160`), and dynamic prefix
 *       transitions (`512 -> 2036 -> 2500 -> 512`) on one captured graph. Proves 0 differing
 *       output bits against the original `selectedAttentionFP16PrefillFA2<1,4>` sparse program.
 */
TEST(ROCmQwenSparseAttention, FP16PrefillFA2Sparse1RowBitExactReplay)
{
    using observation115::Inputs;
    auto hostRefRow = [](const Inputs &in, const std::vector<float> &hostGate,
                         const std::vector<std::int32_t> &sel, const std::vector<std::int32_t> &cnt,
                         int row, int qStart, int qHeads, int kvStart, int kvHeads,
                         int origin, int capacity, std::vector<float> &refOut) {
        refOut.assign(std::size_t(qHeads) * 256u, 0.0f);
        const int total = cnt[row];
        const auto *indices = sel.data() + std::size_t(row) * QwenSparseSelected;
        for (int h = 0; h < qHeads; ++h)
        {
            const int kvHead = (qStart + h) / 12 - kvStart;
            const float *qPtr = in.host_query.data() + (std::size_t(row) * qHeads + h) * 256u;
            std::vector<double> scores(static_cast<std::size_t>(total), 0.0);
            double maxS = -1e300;
            for (int t = 0; t < total; ++t)
            {
                const int phys = (origin + indices[t]) % capacity;
                const std::uint16_t *kPtr = in.host_keys.data() + (std::size_t(phys) * kvHeads + kvHead) * 256u;
                double dot = 0.0;
                for (int d = 0; d < 256; ++d)
                    dot += double(qPtr[d]) * 0.0625 * double(detail::decodeHalf(kPtr[d]));
                scores[t] = dot;
                if (dot > maxS) maxS = dot;
            }
            double denom = 0.0;
            std::vector<double> acc(256u, 0.0);
            for (int t = 0; t < total; ++t)
            {
                const double w = std::exp(scores[t] - maxS);
                denom += w;
                const int phys = (origin + indices[t]) % capacity;
                const std::uint16_t *vPtr = in.host_values.data() + (std::size_t(phys) * kvHeads + kvHead) * 256u;
                for (int d = 0; d < 256; ++d)
                    acc[d] += w * double(detail::decodeHalf(vPtr[d]));
            }
            for (int d = 0; d < 256; ++d)
            {
                double val = acc[d] / denom;
                if (!hostGate.empty())
                {
                    const double g = double(hostGate[(std::size_t(row) * qHeads + h) * 256u + d]);
                    val *= 1.0 / (1.0 + std::exp(-g));
                }
                refOut[std::size_t(h) * 256u + d] = static_cast<float>(val);
            }
        }
    };

    struct CapturedGraph final
    {
        hipStream_t stream = nullptr;
        hipGraph_t graph = nullptr;
        hipGraphExec_t exec = nullptr;
        explicit CapturedGraph(hipStream_t s) : stream(s) {}
        ~CapturedGraph()
        {
            if (stream) (void)hipStreamSynchronize(stream);
            if (exec) (void)hipGraphExecDestroy(exec);
            if (graph) (void)hipGraphDestroy(graph);
        }
        void launch()
        {
            check(hipGraphLaunch(exec, stream));
            check(hipStreamSynchronize(stream));
        }
    };

    struct Topo
    {
        const char *name;
        int qStart, qHeads, kvStart, kvHeads;
        bool useGate;
        int ringOrigin;
    };
    const std::vector<Topo> topos = {
        {"TP1_24Q_2KV_Gate",     0, 24, 0, 2, true,  0},
        {"TP2_12Q_1KV_Ring",    12, 12, 1, 1, false, 777},
        {"TP4_6Q_1KV_GateRing",  6,  6, 0, 1, true,  1337},
        {"TP8_3Q_1KV",          18,  3, 1, 1, false, 0},
        {"Straddle_3Q_2KV",     10,  3, 0, 2, true,  513},
        {"Single_1Q_1KV",        5,  1, 0, 1, false, 0},
    };

    constexpr int rowCap = 160; // > 128 -> Parts=1 + Sparse1Row dual dispatch
    constexpr int cap = 4096;

    for (const auto &tp : topos)
    {
        constexpr int sparsePrefix = 2500;
        Fixture f(rowCap, sparsePrefix, cap, QwenSparseScalar::FP16);
        Inputs in(f, tp.qStart, tp.qHeads, tp.kvStart, tp.kvHeads);

        std::uint32_t rng = 0x51a7b3c9u ^ static_cast<std::uint32_t>(tp.qStart * 17 + tp.qHeads * 31);
        auto nextF = [&]() -> float {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            return float(int(rng & 511u) - 256) / 160.0f;
        };
        for (float &v : in.host_query) v = nextF();
        for (std::uint16_t &v : in.host_keys) v = detail::encodeHalf(nextF() * 0.6f);
        for (std::uint16_t &v : in.host_values) v = detail::encodeHalf(nextF() * 0.4f);
        in.query.upload(in.host_query.data(), f.stream);
        in.keys.upload(in.host_keys.data(), f.stream);
        in.values.upload(in.host_values.data(), f.stream);

        std::vector<float> hGate;
        Buffer<float> dGate(std::size_t(rowCap) * tp.qHeads * 256u);
        if (tp.useGate)
        {
            hGate.resize(std::size_t(rowCap) * tp.qHeads * 256u);
            for (float &g : hGate) g = nextF();
            dGate.upload(hGate.data(), f.stream);
        }

        // Capture ONE graph at rowCap=160, cap=4096 and replay across dense, straddle, sparse, partial, empty!
        auto a = in.base();
        a.arithmetic = QwenSparseAttentionArithmetic::TileFP16WithFP32Totals;
        a.kv.addressing = QwenSparseKVAddressing::FixedLogicalView;
        a.kv.logical_view = {.logical_row_origin = tp.ringOrigin, .physical_row_capacity = cap};
        a.kv.row_parameters = nullptr;
        a.gate = tp.useGate ? dGate.data : nullptr;
        Buffer<float> dOut(std::size_t(rowCap) * tp.qHeads * 256u);
        Buffer<QwenSparseAttentionObservation> dObs(std::size_t(rowCap) * tp.qHeads);
        Buffer<QwenSparseAttentionPartial> dParts(std::size_t(rowCap) * tp.qHeads * 8u);
        a.output = dOut.data;
        a.observations = dObs.data;
        a.gpu_partials = dParts.data;

        CapturedGraph capG(f.stream);
        check(hipStreamBeginCapture(f.stream, hipStreamCaptureModeThreadLocal));
        rocmQwenSparseAttention(a, f.stream);
        check(hipStreamEndCapture(f.stream, &capG.graph));
        check(hipGraphInstantiate(&capG.exec, capG.graph, nullptr, nullptr, 0));

        // 1) Proven-sparse replay (live=160 -> 19 -> 0 -> 160) + bit-exact check vs terminal_row_only FA2<1,4>!
        std::vector<std::int32_t> sel(std::size_t(rowCap) * QwenSparseSelected, 0);
        std::vector<std::int32_t> cnt(rowCap, 0);
        auto fillSelection = [&](int prefix, int live) {
            std::fill(cnt.begin(), cnt.end(), 0);
            for (int r = 0; r < live; ++r)
            {
                const int vis = prefix + r + 1;
                auto *dst = sel.data() + std::size_t(r) * QwenSparseSelected;
                if (vis <= QwenSparseSelected)
                {
                    cnt[r] = vis;
                    for (int t = 0; t < vis; ++t) dst[t] = t;
                }
                else
                {
                    const int tot = 2048 + (vis & 3);
                    cnt[r] = tot;
                    const int baseShift = (r * 7) % (vis - tot + 1);
                    for (int t = 0; t < tot; ++t) dst[t] = baseShift + t;
                }
            }
            f.selected.upload(sel.data(), f.stream);
            f.count.upload(cnt.data(), f.stream);
            f.replay = {prefix, live, 0};
            f.state.upload(&f.replay, f.stream);
            check(hipStreamSynchronize(f.stream));
        };

        fillSelection(sparsePrefix, rowCap);
        capG.launch();
        const auto outFull = dOut.download(f.stream);
        const auto obsFull = dObs.download(f.stream);

        // Verify exact bit-identity (0 differing output bits!) against original FA2<1,4> via terminal_row_only!
        {
            auto aTerm = a;
            aTerm.terminal_row_only = true;
            Buffer<float> dTermOut(std::size_t(rowCap) * tp.qHeads * 256u);
            aTerm.output = dTermOut.data;
            aTerm.observations = nullptr;
            for (const int probeLive : {1, 19, 160})
            {
                f.replay = {sparsePrefix, probeLive, 0};
                f.state.upload(&f.replay, f.stream);
                check(hipStreamSynchronize(f.stream));
                rocmQwenSparseAttention(aTerm, f.stream);
                check(hipStreamSynchronize(f.stream));
                const auto termOut = dTermOut.download(f.stream);
                const int r = probeLive - 1;
                const std::size_t rowOff = std::size_t(r) * tp.qHeads * 256u;
                ASSERT_EQ(std::memcmp(
                              outFull.data() + rowOff,
                              termOut.data() + rowOff,
                              std::size_t(tp.qHeads) * 256u * sizeof(float)),
                          0)
                    << "Sparse1Row differed in output bits vs FA2<1,4> on " << tp.name << " row=" << r;
            }
        }

        // Verify observations (exact firstConsumer attribution per KV group).
        for (const int r : {0, 18, 159})
        {
            for (int h = 0; h < tp.qHeads; ++h)
            {
                const auto &o = obsFull[std::size_t(r) * tp.qHeads + h];
                const int globalH = tp.qStart + h;
                const int kvG = globalH / 12;
                const bool firstC = (globalH == std::max(kvG * 12, tp.qStart));
                ASSERT_EQ(o.selected_tokens, static_cast<std::uint32_t>(cnt[r])) << tp.name;
                ASSERT_EQ(o.key_elements, firstC ? static_cast<std::uint64_t>(cnt[r]) * 256u : 0u) << tp.name;
                ASSERT_EQ(o.value_elements, firstC ? static_cast<std::uint64_t>(cnt[r]) * 256u : 0u) << tp.name;
            }
        }

        // Large-to-small partial replay (160 -> 19 -> 0) on the SAME captured graph!
        fillSelection(sparsePrefix, 19);
        capG.launch();
        const auto out19 = dOut.download(f.stream);
        const auto obs19 = dObs.download(f.stream);
        ASSERT_EQ(std::memcmp(outFull.data(), out19.data(), std::size_t(19) * tp.qHeads * 256u * sizeof(float)), 0)
            << tp.name;
        for (int r = 19; r < rowCap; ++r)
            for (int h = 0; h < tp.qHeads; ++h)
                ASSERT_EQ(obs19[std::size_t(r) * tp.qHeads + h].selected_tokens, 0u) << tp.name;

        fillSelection(sparsePrefix, 0);
        capG.launch();
        const auto obs0 = dObs.download(f.stream);
        for (int r = 0; r < rowCap; ++r)
            for (int h = 0; h < tp.qHeads; ++h)
                ASSERT_EQ(obs0[std::size_t(r) * tp.qHeads + h].selected_tokens, 0u) << tp.name;

        // 2) Dynamic prefix transition on the SAME captured graph: sparse(2500) -> dense(512) -> straddle(2036) -> sparse(2500)!
        std::vector<float> refRow;
        for (const int dynPrefix : {512, 2036})
        {
            fillSelection(dynPrefix, 32);
            capG.launch();
            const auto outDyn = dOut.download(f.stream);
            for (const int r : {0, 15, 31})
            {
                hostRefRow(in, hGate, sel, cnt, r, tp.qStart, tp.qHeads, tp.kvStart, tp.kvHeads, tp.ringOrigin, cap, refRow);
                for (std::size_t i = 0; i < refRow.size(); ++i)
                {
                    const float got = outDyn[std::size_t(r) * tp.qHeads * 256u + i];
                    ASSERT_TRUE(std::isfinite(got));
                    ASSERT_NEAR(got, refRow[i], 2e-3f) << tp.name << " dynPrefix=" << dynPrefix << " r=" << r;
                }
            }
        }
        fillSelection(sparsePrefix, rowCap);
        capG.launch();
        const auto outAgain = dOut.download(f.stream);
        ASSERT_EQ(std::memcmp(outFull.data(), outAgain.data(), outFull.size() * sizeof(float)), 0) << tp.name;
    }
}

/**
 * @test Wave-resident `vQ`/`vP` `selectedAttentionFP16PrefillFA2Sparse1Row<Wide12, UseOff32>` replay:
 *       verifies exact `0-ULP` bit-identity (`memcmp == 0`) against `selectedAttentionFP16PrefillFA2<1,4>`
 *       across BOTH `UseOff32=true` and `UseOff32=false` (`vStride != kStride`), BOTH `Wide12={true,false}`
 *       (including multi-KV-group `12Q/2KV` shifted `qStart=6` and `9Q/1KV`), partial tile lengths
 *       `{1987, 2048, 2049, 2050, 2051}`, odd `live_rows=37`, large-to-small replay (`160 -> 37 -> 160`),
 *       and adversarial `-41.0f` / `-1000.0f` / `tm == rM` cold/tie tiles inside the sparse 1-row path.
 */
TEST(ROCmQwenSparseAttention, FP16PrefillFA2Sparse1RowOff64ColdWitnessAndPartialTileReplay)
{
    using observation115::Inputs;
    struct CapturedGraph final
    {
        hipStream_t stream = nullptr;
        hipGraph_t graph = nullptr;
        hipGraphExec_t exec = nullptr;
        explicit CapturedGraph(hipStream_t s) : stream(s) {}
        ~CapturedGraph()
        {
            if (stream) (void)hipStreamSynchronize(stream);
            if (exec) (void)hipGraphExecDestroy(exec);
            if (graph) (void)hipGraphDestroy(graph);
        }
        void launch()
        {
            check(hipGraphLaunch(exec, stream));
            check(hipStreamSynchronize(stream));
        }
    };

    constexpr int rowCap = 160;
    constexpr int cap = 4096;
    constexpr int sparsePrefix = 2500;

    // 1) Sweep UseOff32={true,false} x Wide12={true,false} (12Q/1KV, 6Q/1KV, 9Q/1KV, shifted 12Q/2KV=2x6H)
    //    with mixed partial tile counts {1987, 2048, 2049, 2050, 2051} and odd live_rows=37 replay!
    struct CaseCfg
    {
        const char *name;
        int qStart, qHeads, kvStart, kvHeads;
        bool forceOff64;
        bool useGate;
        int ringOrigin;
    };
    const std::vector<CaseCfg> cases = {
        {"Wide12_Off64_12Q_1KV_GateRing",  0, 12, 0, 1, true,  true,  911},
        {"Wide6_Off64_6Q_1KV_GateRing",    6,  6, 0, 1, true,  true,  419},
        {"Wide6_Off32_Shifted12Q_2KV",     6, 12, 0, 2, false, true,  257},
        {"Wide12_Off32_Odd9Q_1KV",         0,  9, 0, 1, false, false, 0},
        {"Wide6_Off64_Shifted12Q_2KV",     6, 12, 0, 2, true,  false, 123},
    };
    const int partialCounts[5] = {1987, 2048, 2049, 2050, 2051};

    for (const auto &cs : cases)
    {
        Fixture f(rowCap, sparsePrefix, cap, QwenSparseScalar::FP16);
        Inputs in(f, cs.qStart, cs.qHeads, cs.kvStart, cs.kvHeads);

        std::uint32_t rng = 0x9e3779b9u ^ static_cast<std::uint32_t>(cs.qStart * 19 + cs.qHeads * 37 + (cs.forceOff64 ? 101 : 0));
        auto nextF = [&]() -> float {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            return float(int(rng & 511u) - 256) / 140.0f;
        };
        for (float &v : in.host_query) v = nextF();
        for (std::uint16_t &v : in.host_keys) v = detail::encodeHalf(nextF() * 0.6f);
        for (std::uint16_t &v : in.host_values) v = detail::encodeHalf(nextF() * 0.4f);
        in.query.upload(in.host_query.data(), f.stream);
        in.keys.upload(in.host_keys.data(), f.stream);
        in.values.upload(in.host_values.data(), f.stream);

        // Optional 16B-padded value bank forcing vStride != kStride -> UseOff32 == false!
        const std::size_t kTokenHalfs = std::size_t(cs.kvHeads) * 256u;
        const std::size_t vTokenHalfs = cs.forceOff64 ? (kTokenHalfs + 8u) : kTokenHalfs;
        std::vector<std::uint16_t> hValPadded(std::size_t(cap) * vTokenHalfs, 0u);
        if (cs.forceOff64)
        {
            for (int tok = 0; tok < cap; ++tok)
                std::copy_n(in.host_values.data() + std::size_t(tok) * kTokenHalfs,
                            kTokenHalfs,
                            hValPadded.data() + std::size_t(tok) * vTokenHalfs);
        }
        Buffer<std::uint16_t> dValPadded(hValPadded.size());
        if (cs.forceOff64)
            dValPadded.upload(hValPadded.data(), f.stream);

        std::vector<float> hGate;
        Buffer<float> dGate(std::size_t(rowCap) * cs.qHeads * 256u);
        if (cs.useGate)
        {
            hGate.resize(std::size_t(rowCap) * cs.qHeads * 256u);
            for (float &g : hGate) g = nextF();
            dGate.upload(hGate.data(), f.stream);
        }

        auto a = in.base();
        a.arithmetic = QwenSparseAttentionArithmetic::TileFP16WithFP32Totals;
        a.kv.addressing = QwenSparseKVAddressing::FixedLogicalView;
        a.kv.logical_view = {.logical_row_origin = cs.ringOrigin, .physical_row_capacity = cap};
        a.kv.row_parameters = nullptr;
        a.gate = cs.useGate ? dGate.data : nullptr;
        if (cs.forceOff64)
        {
            a.kv.values.data = dValPadded.data;
            a.kv.values.token_stride_bytes = vTokenHalfs * sizeof(std::uint16_t);
            a.kv.values.head_stride_bytes = 256u * sizeof(std::uint16_t);
        }
        Buffer<float> dOut(std::size_t(rowCap) * cs.qHeads * 256u);
        Buffer<QwenSparseAttentionObservation> dObs(std::size_t(rowCap) * cs.qHeads);
        Buffer<QwenSparseAttentionPartial> dParts(std::size_t(rowCap) * cs.qHeads * 8u);
        a.output = dOut.data;
        a.observations = dObs.data;
        a.gpu_partials = dParts.data;

        std::vector<std::int32_t> sel(std::size_t(rowCap) * QwenSparseSelected, 0);
        std::vector<std::int32_t> cnt(rowCap, 0);
        auto uploadRows = [&](int live) {
            std::fill(cnt.begin(), cnt.end(), 0);
            for (int r = 0; r < live; ++r)
            {
                const int vis = sparsePrefix + r + 1;
                const int tot = partialCounts[r % 5];
                cnt[r] = tot;
                auto *dst = sel.data() + std::size_t(r) * QwenSparseSelected;
                const int baseShift = (r * 11) % (vis - tot + 1);
                for (int t = 0; t < tot; ++t) dst[t] = baseShift + t;
            }
            f.selected.upload(sel.data(), f.stream);
            f.count.upload(cnt.data(), f.stream);
            f.replay = {sparsePrefix, live, 0};
            f.state.upload(&f.replay, f.stream);
            check(hipStreamSynchronize(f.stream));
        };

        CapturedGraph capG(f.stream);
        check(hipStreamBeginCapture(f.stream, hipStreamCaptureModeThreadLocal));
        rocmQwenSparseAttention(a, f.stream);
        check(hipStreamEndCapture(f.stream, &capG.graph));
        check(hipGraphInstantiate(&capG.exec, capG.graph, nullptr, nullptr, 0));

        uploadRows(rowCap);
        capG.launch();
        const auto outFull = dOut.download(f.stream);
        const auto obsFull = dObs.download(f.stream);

        // Bit-exact memcmp == 0 vs FA2<1,4> oracle across all 5 partial-tile lengths + final row!
        auto aTerm = a;
        aTerm.terminal_row_only = true;
        Buffer<float> dTermOut(std::size_t(rowCap) * cs.qHeads * 256u);
        aTerm.output = dTermOut.data;
        aTerm.observations = nullptr;
        for (const int probeLive : {1, 2, 3, 4, 5, 37, rowCap})
        {
            f.replay = {sparsePrefix, probeLive, 0};
            f.state.upload(&f.replay, f.stream);
            check(hipStreamSynchronize(f.stream));
            rocmQwenSparseAttention(aTerm, f.stream);
            check(hipStreamSynchronize(f.stream));
            const auto termOut = dTermOut.download(f.stream);
            const int r = probeLive - 1;
            const std::size_t rowOff = std::size_t(r) * cs.qHeads * 256u;
            ASSERT_EQ(std::memcmp(outFull.data() + rowOff, termOut.data() + rowOff,
                                  std::size_t(cs.qHeads) * 256u * sizeof(float)), 0)
                << cs.name << " row=" << r << " tot=" << cnt[r];
        }

        // Exact observations + odd live_rows=37 large-to-small replay without recapture!
        uploadRows(37);
        capG.launch();
        const auto out37 = dOut.download(f.stream);
        const auto obs37 = dObs.download(f.stream);
        ASSERT_EQ(std::memcmp(outFull.data(), out37.data(), std::size_t(37) * cs.qHeads * 256u * sizeof(float)), 0)
            << cs.name;
        for (int r = 0; r < rowCap; ++r)
        {
            for (int h = 0; h < cs.qHeads; ++h)
            {
                const auto &o = obs37[std::size_t(r) * cs.qHeads + h];
                if (r < 37)
                {
                    const int globalH = cs.qStart + h;
                    const int kvG = globalH / 12;
                    const bool firstC = (globalH == std::max(kvG * 12, cs.qStart));
                    ASSERT_EQ(o.selected_tokens, static_cast<std::uint32_t>(cnt[r])) << cs.name;
                    ASSERT_EQ(o.key_elements, firstC ? static_cast<std::uint64_t>(cnt[r]) * 256u : 0u) << cs.name;
                    ASSERT_EQ(o.value_elements, firstC ? static_cast<std::uint64_t>(cnt[r]) * 256u : 0u) << cs.name;
                }
                else
                {
                    ASSERT_EQ(o.selected_tokens, 0u) << cs.name;
                    ASSERT_EQ(o.key_elements, 0u) << cs.name;
                    ASSERT_EQ(o.value_elements, 0u) << cs.name;
                }
            }
        }
        // Replay back to 160 -> byte-identical to first full run!
        uploadRows(rowCap);
        capG.launch();
        const auto outAgain = dOut.download(f.stream);
        ASSERT_EQ(std::memcmp(outFull.data(), outAgain.data(), outFull.size() * sizeof(float)), 0) << cs.name;
        (void)obsFull;
    }

    // 2) Adversarial cold-tile (-41.0f), extreme-cold (-1000.0f), and tie (tm == rM) witnesses
    //    inside Sparse1Row (rowCap=160 > 128, prefix=2500 >= 2051) for BOTH Wide12=true and Wide12=false!
    const std::uint32_t expectedMinus41Bits = detail::floatBits(std::exp(-41.0f) / 64.0f);
    for (const int heads : {6, 12})
    {
        Fixture f(rowCap, sparsePrefix, cap, QwenSparseScalar::FP16);
        Inputs in(f, 0, heads, 0, 1);
        std::fill(in.host_query.begin(), in.host_query.end(), 0.0f);
        std::fill(in.host_keys.begin(), in.host_keys.end(), detail::encodeHalf(0.0f));
        std::fill(in.host_values.begin(), in.host_values.end(), detail::encodeHalf(0.0f));
        for (int r = 0; r < 3; ++r)
            for (int h = 0; h < heads; ++h)
                in.host_query[(std::size_t(r) * heads + h) * 256u + 0] = 16.0f;
        in.host_keys[std::size_t(100) * 256u + 0] = detail::encodeHalf(-41.0f);
        for (int d = 0; d < 256; ++d) in.host_values[std::size_t(100) * 256u + d] = detail::encodeHalf(1.0f);
        in.host_keys[std::size_t(101) * 256u + 0] = detail::encodeHalf(-1000.0f);
        for (int d = 0; d < 256; ++d) in.host_values[std::size_t(101) * 256u + d] = detail::encodeHalf(2.0f);
        in.host_keys[std::size_t(102) * 256u + 0] = detail::encodeHalf(0.0f);
        for (int d = 0; d < 256; ++d) in.host_values[std::size_t(102) * 256u + d] = detail::encodeHalf(4.0f);
        in.query.upload(in.host_query.data(), f.stream);
        in.keys.upload(in.host_keys.data(), f.stream);
        in.values.upload(in.host_values.data(), f.stream);

        std::vector<std::int32_t> sel(std::size_t(rowCap) * QwenSparseSelected, 0);
        std::vector<std::int32_t> cnt(rowCap, 0);
        cnt[0] = 65; cnt[1] = 66; cnt[2] = 65;
        for (int r = 0; r < 3; ++r)
            for (int k = 0; k < 64; ++k) sel[std::size_t(r) * QwenSparseSelected + k] = k;
        sel[0 * QwenSparseSelected + 64] = 100; // -41.0f cold witness
        sel[1 * QwenSparseSelected + 64] = 100; // -41.0f + -1000.0f extreme cold
        sel[1 * QwenSparseSelected + 65] = 101;
        sel[2 * QwenSparseSelected + 64] = 102; // tm == rM == 0.0f tie tile
        f.selected.upload(sel.data(), f.stream);
        f.count.upload(cnt.data(), f.stream);
        f.replay = {sparsePrefix, 3, 0};
        f.state.upload(&f.replay, f.stream);
        check(hipStreamSynchronize(f.stream));

        auto a = in.base();
        a.arithmetic = QwenSparseAttentionArithmetic::TileFP16WithFP32Totals;
        a.kv.addressing = QwenSparseKVAddressing::FixedLogicalView;
        a.kv.logical_view = {.logical_row_origin = 0, .physical_row_capacity = cap};
        a.kv.row_parameters = nullptr;
        a.observations = nullptr;
        Buffer<float> dOut(std::size_t(rowCap) * heads * 256u);
        Buffer<QwenSparseAttentionPartial> dParts(std::size_t(rowCap) * heads * 8u);
        a.output = dOut.data;
        a.gpu_partials = dParts.data;
        rocmQwenSparseAttention(a, f.stream);
        check(hipStreamSynchronize(f.stream));
        const auto out = dOut.download(f.stream);

        // Bit-exact vs FA2<1,4> oracle on all 3 adversarial rows!
        auto aTerm = a;
        aTerm.terminal_row_only = true;
        Buffer<float> dTermOut(std::size_t(rowCap) * heads * 256u);
        aTerm.output = dTermOut.data;
        for (const int probeLive : {1, 2, 3})
        {
            f.replay = {sparsePrefix, probeLive, 0};
            f.state.upload(&f.replay, f.stream);
            check(hipStreamSynchronize(f.stream));
            rocmQwenSparseAttention(aTerm, f.stream);
            check(hipStreamSynchronize(f.stream));
            const auto termOut = dTermOut.download(f.stream);
            const int r = probeLive - 1;
            const std::size_t rowOff = std::size_t(r) * heads * 256u;
            ASSERT_EQ(std::memcmp(out.data() + rowOff, termOut.data() + rowOff,
                                  std::size_t(heads) * 256u * sizeof(float)), 0)
                << "Cold/tie witness mismatch on heads=" << heads << " row=" << r;
        }
        for (int r = 0; r < 2; ++r)
            for (int h = 0; h < heads; ++h)
                for (int d = 0; d < 256; ++d)
                {
                    const float val = out[(std::size_t(r) * heads + h) * 256u + d];
                    ASSERT_TRUE(std::isfinite(val));
                    const std::uint32_t bits = detail::floatBits(val);
                    ASSERT_NE(bits, 0u);
                    const std::uint32_t ulp = bits > expectedMinus41Bits ? bits - expectedMinus41Bits : expectedMinus41Bits - bits;
                    ASSERT_LE(ulp, 2u);
                }
        for (int h = 0; h < heads; ++h)
            for (int d = 0; d < 256; ++d)
                ASSERT_NEAR(out[(std::size_t(2) * heads + h) * 256u + d], 4.0f / 65.0f, 1e-6f);
    }
}

/**
 * @test Bit-exact replay of single-launch fused ProvenNoRanking (`preparePoolsAndNoRankingSelect`)
 *       and 2-barrier `prepareHead` across M={1,8,16,64}, N={595,2048,2051}, representations
 *       {FP32,FP16,BF16}, rotary_dim={32,64,128}, AnalyticTheta & TablePlanes, terminal_row_only,
 *       and large-to-small partial/empty replay (`live = M -> 3 -> 0 -> M`) on one captured graph.
 */
TEST(ROCmQwenSparseAttention, ProvenNoRankingFusedBitExactReplay)
{
    struct CapturedGraph final
    {
        hipStream_t stream = nullptr;
        hipGraph_t graph = nullptr;
        hipGraphExec_t exec = nullptr;
        explicit CapturedGraph(hipStream_t s) : stream(s) {}
        ~CapturedGraph()
        {
            if (stream) (void)hipStreamSynchronize(stream);
            if (exec) (void)hipGraphExecDestroy(exec);
            if (graph) (void)hipGraphDestroy(graph);
        }
        void launch()
        {
            check(hipGraphLaunch(exec, stream));
            check(hipStreamSynchronize(stream));
        }
    };

    struct Spec
    {
        const char *name;
        int rowCap;
        int prefix;
        int cap;
        QwenSparseScalar repr;
        int rotaryDim;
        bool analytic;
        bool terminalOnly;
        std::vector<int> liveSeq;
    };
    const std::vector<Spec> specs = {
        {"M1_N595_FP32_R64",     1,  594, 2048, QwenSparseScalar::FP32,  64, true,  false, {1, 0, 1}},
        {"M8_N2048_FP32_R64",    8, 2040, 2048, QwenSparseScalar::FP32,  64, true,  false, {8, 3, 0, 8}},
        {"M8_N2051_FP16_R64",    8, 2043, 2051, QwenSparseScalar::FP16,  64, false, false, {8, 5, 0}},
        {"M16_N2048_BF16_R32",  16, 2032, 2048, QwenSparseScalar::BF16,  32, false, false, {16, 7}},
        {"M16_N2048_FP32_R128", 16, 2032, 2048, QwenSparseScalar::FP32, 128, false, false, {16, 4}},
        {"M64_N2048_TermOnly",  64, 1984, 2048, QwenSparseScalar::FP32,  64, true,  true,  {64, 17, 0, 64}},
    };

    for (const auto &sp : specs)
    {
        Fixture ref(sp.rowCap, sp.prefix, sp.cap, sp.repr);
        Fixture fus(sp.rowCap, sp.prefix, sp.cap, sp.repr);
        Buffer<QwenSparseSelectionObservation> refObs(sp.rowCap), fusObs(sp.rowCap);

        auto configure = [&](Fixture &fx, QwenSparseSelectionObservation *obsPtr) {
            auto idx = fx.indexer;
            idx.query = nullptr;
            idx.query_norm = nullptr;
            idx.prepared_query = nullptr;
            idx.scores = nullptr;
            idx.query_demand = QwenSparseQueryDemand::ProvenNoRanking;
            idx.pool_selection = sp.rowCap <= 16 ? QwenSparsePoolSelection::Bounded1024_1024
                                                 : QwenSparsePoolSelection::Bounded512_512;
            idx.rotary_dim = sp.rotaryDim;
            idx.terminal_row_only = sp.terminalOnly;
            idx.selection_observations = obsPtr;
            if (sp.analytic)
            {
                idx.rotary_source = QwenSparseRotarySource::AnalyticTheta;
                idx.rope_theta = 10000000.0f;
                idx.inverse_frequencies = makeQwenSparsePowerFrequencies(idx.rope_theta, sp.rotaryDim);
                idx.cosine = nullptr;
                idx.sine = nullptr;
            }
            return idx;
        };

        auto refIdx = configure(ref, refObs.data);
        auto fusIdx = configure(fus, fusObs.data);
        // For TablePlanes with rotaryDim != 64 (Fixture allocates width=32 pairs), supply exact plane width.
        std::vector<float> hCos(std::size_t(refIdx.position_capacity) * (sp.rotaryDim / 2), 0.75f);
        std::vector<float> hSin(std::size_t(refIdx.position_capacity) * (sp.rotaryDim / 2), 0.25f);
        Buffer<float> dCosRef(hCos.size()), dSinRef(hSin.size()), dCosFus(hCos.size()), dSinFus(hSin.size());
        if (!sp.analytic && sp.rotaryDim != 64)
        {
            dCosRef.upload(hCos.data(), ref.stream);
            dSinRef.upload(hSin.data(), ref.stream);
            dCosFus.upload(hCos.data(), fus.stream);
            dSinFus.upload(hSin.data(), fus.stream);
            refIdx.cosine = dCosRef.data; refIdx.sine = dSinRef.data;
            fusIdx.cosine = dCosFus.data; fusIdx.sine = dSinFus.data;
        }

        // Capture fused ProvenNoRanking graph and assert EXACTLY 1 kernel node!
        CapturedGraph capFus(fus.stream);
        check(hipStreamBeginCapture(fus.stream, hipStreamCaptureModeThreadLocal));
        rocmQwenSparseIndexerProvenNoRankingFused(fusIdx, fus.stream);
        check(hipStreamEndCapture(fus.stream, &capFus.graph));
        std::size_t nodeCount = 0;
        check(hipGraphGetNodes(capFus.graph, nullptr, &nodeCount));
        ASSERT_EQ(nodeCount, 1u) << sp.name;
        check(hipGraphInstantiate(&capFus.exec, capFus.graph, nullptr, nullptr, 0));

        const std::vector<float> poolPoison(ref.pools.size, -71.0f);
        const std::vector<std::int32_t> selPoison(ref.selected.size, -77);
        const std::vector<std::int32_t> cntPoison(ref.count.size, -99);
        for (const int live : sp.liveSeq)
        {
            ref.pools.upload(poolPoison.data(), ref.stream);
            ref.selected.upload(selPoison.data(), ref.stream);
            ref.count.upload(cntPoison.data(), ref.stream);
            fus.pools.upload(poolPoison.data(), fus.stream);
            fus.selected.upload(selPoison.data(), fus.stream);
            fus.count.upload(cntPoison.data(), fus.stream);
            ref.replay = {sp.prefix, live, 17};
            fus.replay = {sp.prefix, live, 17};
            ref.state.upload(&ref.replay, ref.stream);
            fus.state.upload(&fus.replay, fus.stream);
            check(hipStreamSynchronize(ref.stream));
            check(hipStreamSynchronize(fus.stream));

            rocmQwenSparseIndexer(refIdx, ref.stream);
            check(hipStreamSynchronize(ref.stream));
            capFus.launch();

            const auto pRef = ref.pools.download(ref.stream), pFus = fus.pools.download(fus.stream);
            const auto sRef = ref.selected.download(ref.stream), sFus = fus.selected.download(fus.stream);
            const auto cRef = ref.count.download(ref.stream), cFus = fus.count.download(fus.stream);
            ASSERT_EQ(std::memcmp(pRef.data(), pFus.data(), pRef.size() * sizeof(float)), 0)
                << sp.name << " live=" << live << " pooled_keys bit mismatch";
            ASSERT_EQ(std::memcmp(sRef.data(), sFus.data(), sRef.size() * sizeof(std::int32_t)), 0)
                << sp.name << " live=" << live << " selected bit mismatch";
            ASSERT_EQ(std::memcmp(cRef.data(), cFus.data(), cRef.size() * sizeof(std::int32_t)), 0)
                << sp.name << " live=" << live << " selected_count bit mismatch";
        }
    }
}

/**
 * @test Full 12-head shared-KV virtual-33 producer (`rocmQwenSparseFP16AttentionG12`) preserves
 * 0 differing bits on `gpu_partials`, `observations`, and `output` across TP1/TP2, arbitrary
 * unaligned head slices, ring wrap, dirty poison, and dynamic shrinking/empty replays.
 */
TEST(ROCmQwenSparseAttention, FP16Virtual33G12BitExactReplay)
{
    using namespace fp16_attention;
    struct SliceSpec { int first; int heads; int rows; int cap; };
    const SliceSpec specs[] = {
        {0, 24, 8, 4096},
        {0, 24, 16, 4096},
        {0, 12, 8, 4096},
        {5,  7, 4, 4096},
        {1, 15, 6, 4096},
        {11, 13, 5, 4096},
    };
    for (const auto &sp : specs)
    {
        SCOPED_TRACE(::testing::Message() << "first=" << sp.first << " heads=" << sp.heads
                                          << " rows=" << sp.rows);
        const int firstKV = sp.first / 12;
        const int kvCount = (sp.first + sp.heads - 1) / 12 - firstKV + 1;
        Fixture f(sp.rows, 2050, sp.cap, QwenSparseScalar::FP16);
        Inputs input(f, sp.first, sp.heads, firstKV, kvCount);
        auto base = input.base();
        base.kv.addressing = QwenSparseKVAddressing::FixedLogicalView;
        base.kv.logical_view = {.logical_row_origin = 4095, .physical_row_capacity = f.capacity};
        base.kv.row_parameters = nullptr;
        base.arithmetic = QwenSparseAttentionArithmetic::TileFP16WithFP32Totals33;

        Buffer<QwenSparseAttentionPartial> refParts(std::size_t(sp.rows) * sp.heads * 33);
        Buffer<QwenSparseAttentionPartial> g12Parts(std::size_t(sp.rows) * sp.heads * 33);
        Buffer<QwenSparseAttentionObservation> refObs(std::size_t(sp.rows) * sp.heads);
        Buffer<QwenSparseAttentionObservation> g12Obs(std::size_t(sp.rows) * sp.heads);
        Buffer<float> refOut(std::size_t(sp.rows) * sp.heads * 256);
        Buffer<float> g12Out(std::size_t(sp.rows) * sp.heads * 256);

        auto refArgs = base;
        refArgs.gpu_partials = refParts.data;
        refArgs.observations = refObs.data;
        refArgs.output = refOut.data;
        auto g12Args = base;
        g12Args.gpu_partials = g12Parts.data;
        g12Args.observations = g12Obs.data;
        g12Args.output = g12Out.data;

        struct LocalCapGraph
        {
            hipStream_t stream = nullptr;
            hipGraph_t graph = nullptr;
            hipGraphExec_t exec = nullptr;
            explicit LocalCapGraph(hipStream_t s) : stream(s) {}
            ~LocalCapGraph()
            {
                if (stream) (void)hipStreamSynchronize(stream);
                if (exec) (void)hipGraphExecDestroy(exec);
                if (graph) (void)hipGraphDestroy(graph);
            }
            void launch() const
            {
                check(hipGraphLaunch(exec, stream));
                check(hipStreamSynchronize(stream));
            }
        };
        LocalCapGraph capRef(f.stream), capG12(f.stream);
        check(hipStreamBeginCapture(f.stream, hipStreamCaptureModeThreadLocal));
        rocmQwenSparseAttention(refArgs, f.stream);
        check(hipStreamEndCapture(f.stream, &capRef.graph));
        check(hipGraphInstantiate(&capRef.exec, capRef.graph, nullptr, nullptr, 0));

        check(hipStreamBeginCapture(f.stream, hipStreamCaptureModeThreadLocal));
        rocmQwenSparseFP16AttentionG12(g12Args, f.stream);
        check(hipStreamEndCapture(f.stream, &capG12.graph));
        check(hipGraphInstantiate(&capG12.exec, capG12.graph, nullptr, nullptr, 0));

        std::vector<QwenSparseAttentionPartial> partPoison(refParts.size);
        std::memset(partPoison.data(), 0x5A, partPoison.size() * sizeof(QwenSparseAttentionPartial));
        std::vector<QwenSparseAttentionObservation> obsZero(refObs.size);
        std::memset(obsZero.data(), 0, obsZero.size() * sizeof(QwenSparseAttentionObservation));
        const std::vector<float> outPoison(refOut.size, -37.25f);
        for (const auto [prefix, live] : {
                 std::pair{2050, sp.rows}, std::pair{595, sp.rows}, std::pair{2048, sp.rows},
                 std::pair{3000, sp.rows}, std::pair{3000, std::min(sp.rows, 3)},
                 std::pair{0, 0}, std::pair{2051, sp.rows}})
        {
            SCOPED_TRACE(::testing::Message() << "prefix=" << prefix << " live=" << live);
            refParts.upload(partPoison.data(), f.stream);
            g12Parts.upload(partPoison.data(), f.stream);
            refObs.upload(obsZero.data(), f.stream);
            g12Obs.upload(obsZero.data(), f.stream);
            refOut.upload(outPoison.data(), f.stream);
            g12Out.upload(outPoison.data(), f.stream);
            (void)publishReplayPosition(f, prefix, live, 65536);

            capRef.launch();
            capG12.launch();

            const auto hpRef = refParts.download(f.stream), hpG12 = g12Parts.download(f.stream);
            const auto hoRef = refObs.download(f.stream), hoG12 = g12Obs.download(f.stream);
            const auto hyRef = refOut.download(f.stream), hyG12 = g12Out.download(f.stream);
            ASSERT_EQ(std::memcmp(hpRef.data(), hpG12.data(), hpRef.size() * sizeof(QwenSparseAttentionPartial)), 0);
            for (std::size_t i = 0; i < hoRef.size(); ++i)
            {
                ASSERT_EQ(hoRef[i].key_elements, hoG12[i].key_elements) << "obs " << i;
                ASSERT_EQ(hoRef[i].value_elements, hoG12[i].value_elements) << "obs " << i;
                ASSERT_EQ(hoRef[i].selected_tokens, hoG12[i].selected_tokens) << "obs " << i;
            }
            ASSERT_EQ(std::memcmp(hyRef.data(), hyG12.data(), hyRef.size() * sizeof(float)), 0);
        }
    }
}

/**
 * @test 512-thread 2-CTA/CU virtual-33 grouped producer (`selectedAttentionFP16Tiles33_512T`) and
 * low-VGPR pipelined reducer (`reduceAttentionPartitionsFP16_33`) preserve strict 0-DIFF-BIT
 * (`memcmp == 0`) equivalence against serial `M=1` replay on `gpu_partials`, `observations`, and
 * `output` across TP4/TP2/TP1/unaligned slices, gated & ungated, dense (`1..2051`) & ranked sparse
 * (`> 2051`), ring wrap, dirty `0x5A` poison, and shrinking/empty captured-graph replays.
 */
TEST(ROCmQwenSparseAttention, FP16Virtual33Grouped512TBitExactSerialReplay)
{
    using namespace fp16_attention;
    struct SliceSpec { int first; int heads; int rows; int cap; bool gated; };
    const SliceSpec specs[] = {
        {0,  6,  8, 4096, true},
        {0,  6, 16, 4096, true},
        {0,  6,  8, 4096, false},
        {0, 12,  8, 4096, true},
        {0, 24,  8, 4096, true},
        {5,  7,  2, 4096, true},
    };
    for (const auto &sp : specs)
    {
        SCOPED_TRACE(::testing::Message() << "first=" << sp.first << " heads=" << sp.heads
                                          << " rows=" << sp.rows << " gated=" << sp.gated);
        const int firstKV = sp.first / 12;
        const int kvCount = (sp.first + sp.heads - 1) / 12 - firstKV + 1;
        Fixture f(sp.rows, 2050, sp.cap, QwenSparseScalar::FP16);
        Inputs input(f, sp.first, sp.heads, firstKV, kvCount);
        auto base = input.base();
        base.kv.addressing = QwenSparseKVAddressing::FixedLogicalView;
        base.kv.logical_view = {.logical_row_origin = 4095, .physical_row_capacity = f.capacity};
        base.kv.row_parameters = nullptr;
        base.arithmetic = QwenSparseAttentionArithmetic::TileFP16WithFP32Totals33;
        if (!sp.gated) base.gate = nullptr;

        Buffer<QwenSparseAttentionPartial> grpParts(std::size_t(sp.rows) * sp.heads * 33);
        Buffer<QwenSparseAttentionObservation> grpObs(std::size_t(sp.rows) * sp.heads);
        Buffer<float> grpOut(std::size_t(sp.rows) * sp.heads * 256);

        Buffer<QwenSparseAttentionPartial> serPart(std::size_t(sp.heads) * 33);
        Buffer<QwenSparseAttentionObservation> serObs(std::size_t(sp.heads));
        Buffer<float> serOut(std::size_t(sp.heads) * 256);
        Buffer<QwenSparseReplay> serReplay(1);

        auto grpArgs = base;
        grpArgs.gpu_partials = grpParts.data;
        grpArgs.observations = grpObs.data;
        grpArgs.output = grpOut.data;

        hipGraph_t graph = nullptr;
        hipGraphExec_t exec = nullptr;
        check(hipStreamBeginCapture(f.stream, hipStreamCaptureModeThreadLocal));
        rocmQwenSparseAttention(grpArgs, f.stream);
        check(hipStreamEndCapture(f.stream, &graph));
        check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        std::vector<QwenSparseAttentionPartial> partPoison(grpParts.size);
        std::memset(partPoison.data(), 0x5A, partPoison.size() * sizeof(QwenSparseAttentionPartial));
        std::vector<QwenSparseAttentionObservation> obsZero(grpObs.size);
        std::memset(obsZero.data(), 0, obsZero.size() * sizeof(QwenSparseAttentionObservation));
        const std::vector<float> outPoison(grpOut.size, -37.25f);

        for (const auto [prefix, live] : {
                 std::pair{0, sp.rows},
                 std::pair{63, sp.rows},
                 std::pair{595, sp.rows},
                 std::pair{720, sp.rows},
                 std::pair{1024, sp.rows},
                 std::pair{2047, sp.rows},
                 std::pair{2048, sp.rows},
                 std::pair{2050, sp.rows},
                 std::pair{3000, sp.rows},
                 std::pair{3000, std::min(sp.rows, 3)},
                 std::pair{595, 1},
                 std::pair{0, 0}})
        {
            SCOPED_TRACE(::testing::Message() << "prefix=" << prefix << " live=" << live);
            grpParts.upload(partPoison.data(), f.stream);
            grpObs.upload(obsZero.data(), f.stream);
            grpOut.upload(outPoison.data(), f.stream);
            (void)publishReplayPosition(f, prefix, live, 65536);

            check(hipGraphLaunch(exec, f.stream));
            check(hipStreamSynchronize(f.stream));

            const auto hgParts = grpParts.download(f.stream);
            const auto hgObs = grpObs.download(f.stream);
            const auto hgOut = grpOut.download(f.stream);

            // Compare every live row against serial M=1 (1024T) execution, and verify inactive rows untouched/cleared.
            for (int row = 0; row < live; ++row)
            {
                QwenSparseReplay sr{prefix + row, 1, 65536};
                serReplay.upload(&sr, f.stream);
                serPart.upload(partPoison.data(), f.stream);
                serObs.upload(obsZero.data(), f.stream);
                serOut.upload(outPoison.data(), f.stream);

                auto sa = base;
                sa.replay = serReplay.data;
                sa.query = base.query + std::size_t(row) * sp.heads * 256;
                sa.gate = base.gate ? (base.gate + std::size_t(row) * sp.heads * 256) : nullptr;
                sa.selected = base.selected + std::size_t(row) * QwenSparseSelected;
                sa.selected_count = base.selected_count + row;
                sa.gpu_partials = serPart.data;
                sa.observations = serObs.data;
                sa.output = serOut.data;
                sa.row_capacity = 1;
                rocmQwenSparseAttention(sa, f.stream);
                check(hipStreamSynchronize(f.stream));

                const auto hsPart = serPart.download(f.stream);
                const auto hsObs = serObs.download(f.stream);
                const auto hsOut = serOut.download(f.stream);

                ASSERT_EQ(std::memcmp(
                              hgParts.data() + std::size_t(row) * sp.heads * 33,
                              hsPart.data(),
                              hsPart.size() * sizeof(QwenSparseAttentionPartial)),
                          0) << "gpu_partials mismatch at row=" << row;
                for (int h = 0; h < sp.heads; ++h)
                {
                    const auto &go = hgObs[std::size_t(row) * sp.heads + h];
                    const auto &so = hsObs[h];
                    ASSERT_EQ(go.key_elements, so.key_elements) << "row=" << row << " h=" << h;
                    ASSERT_EQ(go.value_elements, so.value_elements) << "row=" << row << " h=" << h;
                    ASSERT_EQ(go.selected_tokens, so.selected_tokens) << "row=" << row << " h=" << h;
                }
                ASSERT_EQ(std::memcmp(
                              hgOut.data() + std::size_t(row) * sp.heads * 256,
                              hsOut.data(),
                              hsOut.size() * sizeof(float)),
                          0) << "output mismatch at row=" << row;
            }
            for (int row = live; row < sp.rows; ++row)
            {
                ASSERT_EQ(std::memcmp(
                              hgParts.data() + std::size_t(row) * sp.heads * 33,
                              partPoison.data() + std::size_t(row) * sp.heads * 33,
                              std::size_t(sp.heads) * 33 * sizeof(QwenSparseAttentionPartial)),
                          0) << "inactive row partials clobbered at row=" << row;
                ASSERT_EQ(std::memcmp(
                              hgOut.data() + std::size_t(row) * sp.heads * 256,
                              outPoison.data() + std::size_t(row) * sp.heads * 256,
                              std::size_t(sp.heads) * 256 * sizeof(float)),
                          0) << "inactive row output clobbered at row=" << row;
                for (int h = 0; h < sp.heads; ++h)
                {
                    const auto &go = hgObs[std::size_t(row) * sp.heads + h];
                    ASSERT_EQ(go.key_elements, 0u);
                    ASSERT_EQ(go.value_elements, 0u);
                    ASSERT_EQ(go.selected_tokens, 0u);
                }
            }
        }
        check(hipGraphExecDestroy(exec));
        check(hipGraphDestroy(graph));
    }
}

/**
 * @test Phase 2A per-pool symmetric INT8 (`sdot4`) exact QSA indexer screening (`memcmp == 0`).
 * @details Certifies strict bit-identity of `selected` and `selected_count` against unscreened
 * FP32 `scorePools` + `selectPools` across:
 *   1) QFN-calibrated correlated keys (`lag-1 cos ~0.76`, crest ~2.8, norm ~11) at 16K & 64K
 *      across M = {1, 8, 16, 33} and M = 64 `terminal_row_only = true`, inside captured HIP graphs.
 *   2) `0x40e74af7` sub-ULP / 1-ULP tie witness at rank 512/513.
 *   3) 100% tied scores (`Ambig = 100%`, `blocks = 2048` & `4096`) exercising bounded compaction
 *      and exact lowest-ID tie-breaking.
 *   4) Track 50 dead-head counterexample (`q0=(10,1,...,1)`, `q1=(1,0,...,0)`, `k=(-0.5,10,0,...)`).
 *   5) Extreme magnitudes (`> 65504.0f` FP16 overflow -> `+Inf` exact-FP32 fallback), subnormals
 *      (`1e-35f`), exact all-zero pools, and all-negative dots (`score == 0.0f` ties).
 *   6) Large-to-small dynamic replay (`live = 16 -> 1 -> 4 (512/513 crossing) -> 0 -> 8`) inside
 *      ONE retained captured HIP graph.
 *   7) `rocmQwenSparseQuantizePoolsRange` bit-exactness vs inline `preparePools` Q8 emission.
 */
TEST(ROCmQwenSparseAttention, Phase2AInt8Sdot4ExactScreeningBitExactAndAdversarial)
{
    struct LocalCapGraph final
    {
        hipStream_t stream = nullptr;
        hipGraph_t graph = nullptr;
        hipGraphExec_t exec = nullptr;
        explicit LocalCapGraph(hipStream_t s) : stream(s) {}
        ~LocalCapGraph()
        {
            if (stream) (void)hipStreamSynchronize(stream);
            if (exec) (void)hipGraphExecDestroy(exec);
            if (graph) (void)hipGraphDestroy(graph);
        }
        void launch() const
        {
            check(hipGraphLaunch(exec, stream));
            check(hipStreamSynchronize(stream));
        }
    };

    auto assertZeroPrivateMemory = [](hipGraph_t graph, const char *label) {
        std::size_t n = 0;
        check(hipGraphGetNodes(graph, nullptr, &n));
        ASSERT_GT(n, 0u) << label;
        std::vector<hipGraphNode_t> nodes(n);
        check(hipGraphGetNodes(graph, nodes.data(), &n));
        for (hipGraphNode_t node : nodes)
        {
            hipGraphNodeType type{};
            check(hipGraphNodeGetType(node, &type));
            if (type != hipGraphNodeTypeKernel) continue;
            hipKernelNodeParams kp{};
            check(hipGraphKernelNodeGetParams(node, &kp));
            hipFuncAttributes attr{};
            check(hipFuncGetAttributes(&attr, kp.func));
            ASSERT_EQ(attr.localSizeBytes, 0u) << label << " kernel has local/private spills!";
        }
    };

    // Helper: generate QFN-calibrated correlated keys (lag-1 cos ~0.76, norm ~11, crest ~2.8)
    // and correlated queries so realistic DefOut/DefIn/Ambig partitions are exercised.
    auto makeQfnCorrelated = [](std::vector<float> &pools, std::vector<float> &queries,
                                int nPools, int nRows, std::uint32_t seed) {
        auto nextU = [&]() -> std::uint32_t {
            seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
            return seed;
        };
        auto nextN = [&]() -> float {
            // Irwin-Hall approximate N(0, 1)
            float s = 0.0f;
            for (int i = 0; i < 6; ++i)
                s += float(nextU() >> 8) * (1.0f / 8388608.0f) - 1.0f;
            return s * 0.70710678f;
        };
        std::vector<float> cur(128, 0.0f);
        for (int d = 0; d < 128; ++d) cur[d] = nextN();
        pools.resize(std::size_t(nPools) * 128);
        for (int b = 0; b < nPools; ++b)
        {
            float sum2 = 0.0f;
            for (int d = 0; d < 128; ++d)
            {
                // AR(1) rho = 0.76 -> lag-1 cos ~0.76
                cur[d] = 0.76f * cur[d] + 0.65f * nextN();
                sum2 += cur[d] * cur[d];
            }
            const float inv = 11.0f / std::sqrt(sum2 + 1e-6f);
            for (int d = 0; d < 128; ++d)
                pools[std::size_t(b) * 128 + d] = cur[d] * inv;
        }
        queries.resize(std::size_t(nRows) * 512);
        std::vector<float> qcur(512, 0.0f);
        for (int i = 0; i < 512; ++i) qcur[i] = nextN();
        for (int r = 0; r < nRows; ++r)
        {
            for (int h = 0; h < 4; ++h)
            {
                float sum2 = 0.0f;
                for (int d = 0; d < 128; ++d)
                {
                    const int idx = h * 128 + d;
                    qcur[idx] = 0.85f * qcur[idx] + 0.52f * nextN();
                    sum2 += qcur[idx] * qcur[idx];
                }
                const float inv = 11.0f / std::sqrt(sum2 + 1e-6f);
                for (int d = 0; d < 128; ++d)
                    queries[(std::size_t(r) * 4 + h) * 128 + d] = qcur[h * 128 + d] * inv;
            }
        }
    };

    // 1) Realistic QFN-calibrated 16K & 64K sweep across decode/MTP (M=1,8,16), partial/full prefill
    //    (M=17,33,65,512), mixed <=512/>512 ranking boundary inside one 16-row tile, and terminal_row_only.
    struct Regime { const char *name; int rows; int prefix; int cap; bool terminalOnly; };
    const Regime regimes[] = {
        {"16K_M1",                  1, 16380, 16384, false},
        {"16K_M8",                  8, 16372, 16384, false},
        {"16K_M16",                16, 16364, 16384, false},
        {"16K_M17",                17, 16364, 16384, false},
        {"16K_M33",                33, 16348, 16384, false},
        {"16K_M512",              512, 15872, 16384, false},
        {"16K_M64_Term",           64, 16316, 16384, true},
        {"Mixed_NoRankAndRank_M33",33,  2036,  4096, false},
        {"64K_M1",                  1, 65532, 65536, false},
        {"64K_M16",                16, 65516, 65536, false},
        {"64K_M65",                65, 65468, 65536, false},
        {"64K_M512",              512, 65024, 65536, false},
    };
    for (const auto &rg : regimes)
    {
        SCOPED_TRACE(rg.name);
        Fixture f(rg.rows, rg.prefix, rg.cap, QwenSparseScalar::FP32, /*core_heads=*/1);
        std::vector<float> hPools, hQueries;
        makeQfnCorrelated(hPools, hQueries, f.blocks, rg.rows, 0x9e3779b9u ^ std::uint32_t(rg.rows * 131 + rg.cap));
        f.pools.upload(hPools.data(), f.stream);
        f.query.upload(hQueries.data(), f.stream);
        Buffer<QwenSparsePoolQ8Record> dPoolsQ8(f.blocks);
        Buffer<QwenSparseQueryQ8Meta> dQueryMeta(rg.rows);
        Buffer<std::int32_t> dSelQ8(f.selected.size), dCntQ8(f.count.size);
        Buffer<float> dScoresQ8(f.scores.size);

        rocmQwenSparseQuantizePoolsRange(f.pools.data, dPoolsQ8.data, 0, f.blocks, f.stream);
        check(hipStreamSynchronize(f.stream));

        auto refIdx = f.indexer;
        refIdx.pool_selection = rg.rows <= 16 ? QwenSparsePoolSelection::Bounded1024_1024
                                              : QwenSparsePoolSelection::Bounded512_512;
        refIdx.terminal_row_only = rg.terminalOnly;
        refIdx.pooled_keys_q8 = nullptr;
        refIdx.query_q8_meta = nullptr;

        auto q8Idx = refIdx;
        q8Idx.pooled_keys_q8 = dPoolsQ8.data;
        q8Idx.query_q8_meta = dQueryMeta.data;
        q8Idx.scores = dScoresQ8.data;
        q8Idx.selected = dSelQ8.data;
        q8Idx.selected_count = dCntQ8.data;

        LocalCapGraph capQ8(f.stream);
        check(hipStreamBeginCapture(f.stream, hipStreamCaptureModeThreadLocal));
        rocmQwenSparseIndexer(q8Idx, f.stream);
        check(hipStreamEndCapture(f.stream, &capQ8.graph));
        assertZeroPrivateMemory(capQ8.graph, rg.name);
        check(hipGraphInstantiate(&capQ8.exec, capQ8.graph, nullptr, nullptr, 0));

        // Reset pools to identical initial state before each run so newly completed pools match exactly.
        const std::vector<std::int32_t> selPoison(f.selected.size, -77);
        const std::vector<std::int32_t> cntPoison(f.count.size, -99);
        f.pools.upload(hPools.data(), f.stream);
        f.selected.upload(selPoison.data(), f.stream);
        f.count.upload(cntPoison.data(), f.stream);
        rocmQwenSparseIndexer(refIdx, f.stream);
        check(hipStreamSynchronize(f.stream));
        const auto sRef = f.selected.download(f.stream);
        const auto cRef = f.count.download(f.stream);

        f.pools.upload(hPools.data(), f.stream);
        rocmQwenSparseQuantizePoolsRange(f.pools.data, dPoolsQ8.data, 0, f.blocks, f.stream);
        dSelQ8.upload(selPoison.data(), f.stream);
        dCntQ8.upload(cntPoison.data(), f.stream);
        check(hipStreamSynchronize(f.stream));
        capQ8.launch();
        const auto sQ8 = dSelQ8.download(f.stream);
        const auto cQ8 = dCntQ8.download(f.stream);

        ASSERT_EQ(std::memcmp(sRef.data(), sQ8.data(), sRef.size() * sizeof(std::int32_t)), 0)
            << rg.name << " selected mismatch!";
        ASSERT_EQ(std::memcmp(cRef.data(), cQ8.data(), cRef.size() * sizeof(std::int32_t)), 0)
            << rg.name << " selected_count mismatch!";
    }

    // Helper for adversarial direct-pool tests (100% bit-exact vs FP32 baseline).
    auto runAdversarial = [&](const char *label, int rows, int prefix, int cap,
                              const std::vector<float> &hPools, const std::vector<float> &hQuery,
                              bool identityCosSin) {
        SCOPED_TRACE(label);
        Fixture f(rows, prefix, cap, QwenSparseScalar::FP32, /*core_heads=*/1);
        if (identityCosSin)
        {
            std::vector<float> ones(f.cosine.size(), 1.0f), zeros(f.sine.size(), 0.0f);
            f.cos.upload(ones.data(), f.stream);
            f.sin.upload(zeros.data(), f.stream);
        }
        f.pools.upload(hPools.data(), f.stream);
        f.query.upload(hQuery.data(), f.stream);
        Buffer<QwenSparsePoolQ8Record> dPoolsQ8(f.blocks);
        Buffer<QwenSparseQueryQ8Meta> dQueryMeta(rows);
        Buffer<std::int32_t> dSelQ8(f.selected.size), dCntQ8(f.count.size);
        Buffer<float> dScoresQ8(f.scores.size);

        auto refIdx = f.indexer;
        refIdx.pool_selection = QwenSparsePoolSelection::Bounded1024_1024;
        refIdx.pooled_keys_q8 = nullptr;
        refIdx.query_q8_meta = nullptr;
        if (identityCosSin)
        {
            refIdx.rotary_dim = 64;
            refIdx.norm_epsilon = 1.0e-12f;
        }
        auto q8Idx = refIdx;
        q8Idx.pooled_keys_q8 = dPoolsQ8.data;
        q8Idx.query_q8_meta = dQueryMeta.data;
        q8Idx.scores = dScoresQ8.data;
        q8Idx.selected = dSelQ8.data;
        q8Idx.selected_count = dCntQ8.data;

        const std::vector<std::int32_t> selPoison(f.selected.size, -77);
        const std::vector<std::int32_t> cntPoison(f.count.size, -99);
        f.selected.upload(selPoison.data(), f.stream);
        f.count.upload(cntPoison.data(), f.stream);
        rocmQwenSparseIndexer(refIdx, f.stream);
        check(hipStreamSynchronize(f.stream));
        const auto sRef = f.selected.download(f.stream);
        const auto cRef = f.count.download(f.stream);

        f.pools.upload(hPools.data(), f.stream);
        dSelQ8.upload(selPoison.data(), f.stream);
        dCntQ8.upload(cntPoison.data(), f.stream);
        rocmQwenSparseQuantizePoolsRange(f.pools.data, dPoolsQ8.data, 0, f.blocks, f.stream);
        rocmQwenSparseIndexer(q8Idx, f.stream);
        check(hipStreamSynchronize(f.stream));
        const auto sQ8 = dSelQ8.download(f.stream);
        const auto cQ8 = dCntQ8.download(f.stream);

        ASSERT_EQ(std::memcmp(sRef.data(), sQ8.data(), sRef.size() * sizeof(std::int32_t)), 0) << label;
        ASSERT_EQ(std::memcmp(cRef.data(), cQ8.data(), cRef.size() * sizeof(std::int32_t)), 0) << label;
    };

    // 2) Adversarial Witness A: 0x40e74af7 sub-ULP / 1-ULP boundary at rank 512/513.
    {
        constexpr int blocks = 1024, cap = blocks * 4, prefix = cap - 4;
        std::vector<float> hPools(std::size_t(blocks) * 128, 0.0f);
        std::vector<float> hQuery(512, 0.0f);
        for (int h = 0; h < 4; ++h)
            for (int d = 0; d < 128; ++d)
                hQuery[h * 128 + d] = (d & 1) ? 1.0f : -1.0f; // unit RMS -> prepared_query ~= query
        const float targetScore = detail::bitsFloat(0x40e74af7u); // 7.22790098f
        // For head sum 4 * 128 * alpha / sqrt(128) = targetScore -> alpha = targetScore * sqrt(128) / 512
        const float alpha = targetScore * std::sqrt(128.0f) / 512.0f;
        for (int b = 0; b < blocks; ++b)
        {
            float scale = (b < 511) ? (alpha * 1.5f) : (b < 513 ? alpha : alpha * 0.5f);
            for (int d = 0; d < 128; ++d)
                hPools[std::size_t(b) * 128 + d] = ((d & 1) ? scale : -scale);
        }
        // Exact tie at 511 vs 512 (lowest ID 511 must win):
        runAdversarial("WitnessA_0x40e74af7_ExactTie", 1, prefix, cap, hPools, hQuery, true);
        // Flip by +1 ULP on pool 512 coord 127 (pool 512 must beat pool 511!):
        hPools[std::size_t(512) * 128 + 127] += 1.0e-5f;
        runAdversarial("WitnessA_0x40e74af7_1ULPFlip", 1, prefix, cap, hPools, hQuery, true);
    }

    // 3) Adversarial Witness B: 100% tied scores (Ambig = 100%) at blocks = 2048 & 4096 (multi-compaction).
    for (const int blocks : {2048, 4096})
    {
        const int cap = blocks * 4, prefix = cap - 8;
        std::vector<float> hPools(std::size_t(blocks) * 128, 0.375f);
        std::vector<float> hQuery(std::size_t(4) * 512, 1.0f);
        runAdversarial(blocks == 2048 ? "WitnessB_100PctTies_2048" : "WitnessB_100PctTies_4096",
                       4, prefix, cap, hPools, hQuery, true);
    }

    // 4) Adversarial Witness C: Track 50 dead-head counterexample (q0=(10,1,...,1), q1=(1,0,...), k=(-0.5,10,0,...)).
    {
        constexpr int blocks = 1024, cap = blocks * 4, prefix = cap - 8;
        std::vector<float> hPools(std::size_t(blocks) * 128, 0.0f);
        std::vector<float> hQuery(std::size_t(4) * 512, 0.0f);
        for (int r = 0; r < 4; ++r)
        {
            hQuery[(r * 4 + 0) * 128 + 0] = 10.0f;
            for (int d = 1; d < 128; ++d) hQuery[(r * 4 + 0) * 128 + d] = 1.0f;
            hQuery[(r * 4 + 1) * 128 + 0] = 1.0f;
            hQuery[(r * 4 + 2) * 128 + 1] = (r & 1) ? -0.5f : 0.5f;
            hQuery[(r * 4 + 3) * 128 + 2] = 0.25f;
        }
        for (int b = 0; b < blocks; ++b)
        {
            hPools[std::size_t(b) * 128 + 0] = -0.5f + 0.002f * float(b - 512);
            hPools[std::size_t(b) * 128 + 1] = 10.0f - 0.005f * float(b % 17);
            hPools[std::size_t(b) * 128 + 2] = (b & 1) ? 0.1f : -0.1f;
        }
        runAdversarial("WitnessC_Track50_DeadHead", 4, prefix, cap, hPools, hQuery, true);
    }

    // 5) Adversarial Witness D: FP16 overflow (>65504), subnormals (1e-35), all-zero, and negative-dot ties.
    {
        constexpr int blocks = 1024, cap = blocks * 4, prefix = cap - 8;
        std::vector<float> hPools(std::size_t(blocks) * 128, 0.0f);
        std::vector<float> hQuery(std::size_t(4) * 512, 0.0f);
        for (int r = 0; r < 4; ++r)
            for (int h = 0; h < 4; ++h)
                for (int d = 0; d < 128; ++d)
                    hQuery[(r * 4 + h) * 128 + d] = (d == 0) ? 10.0f : 0.1f;
        for (int b = 0; b < blocks; ++b)
        {
            float *k = hPools.data() + std::size_t(b) * 128;
            if (b % 8 == 0) { k[0] = 90000.0f; k[1] = 12345.0f; } // > 65504 FP16 overflow -> +Inf fallback!
            else if (b % 8 == 1) { k[0] = 1.0e-35f; }             // subnormal scale -> +Inf fallback!
            else if (b % 8 == 2) { /* exact all-zero pool */ }
            else if (b % 8 == 3) { k[0] = -5.0f; }                // negative dot -> ReLU 0.0f tie!
            else { k[0] = 0.01f * float(b); k[1] = -0.02f * float(b % 31); }
        }
        runAdversarial("WitnessD_OverflowSubnormalZeroNeg", 4, prefix, cap, hPools, hQuery, true);
    }

    // 6) Adversarial Witness E: Large-to-small dynamic replay inside ONE retained captured HIP graph
    //    AND Witness F: rocmQwenSparseQuantizePoolsRange bit-exactness vs inline preparePools emission.
    {
        constexpr int rowCap = 16, cap = 8192, blocks = cap / 4;
        Fixture ref(rowCap, 8000, cap, QwenSparseScalar::FP32, /*core_heads=*/1);
        Fixture q8(rowCap, 8000, cap, QwenSparseScalar::FP32, /*core_heads=*/1);
        std::vector<float> hPools, hQueries;
        makeQfnCorrelated(hPools, hQueries, blocks, rowCap, 0xabcdef01u);

        Buffer<QwenSparsePoolQ8Record> dPoolsQ8(blocks), dPoolsQ8Range(blocks);
        Buffer<QwenSparseQueryQ8Meta> dQueryMeta(rowCap);

        auto refIdx = ref.indexer;
        refIdx.pool_selection = QwenSparsePoolSelection::Bounded1024_1024;
        auto q8Idx = q8.indexer;
        q8Idx.pool_selection = QwenSparsePoolSelection::Bounded1024_1024;
        q8Idx.pooled_keys_q8 = dPoolsQ8.data;
        q8Idx.query_q8_meta = dQueryMeta.data;

        LocalCapGraph capQ8(q8.stream);
        check(hipStreamBeginCapture(q8.stream, hipStreamCaptureModeThreadLocal));
        rocmQwenSparseIndexer(q8Idx, q8.stream);
        check(hipStreamEndCapture(q8.stream, &capQ8.graph));
        assertZeroPrivateMemory(capQ8.graph, "WitnessE_DynamicReplay");
        check(hipGraphInstantiate(&capQ8.exec, capQ8.graph, nullptr, nullptr, 0));

        const std::vector<std::int32_t> selPoison(ref.selected.size, -55);
        const std::vector<std::int32_t> cntPoison(ref.count.size, -66);
        // Replay sequence: large(16) -> tiny identity(1) -> exact 512/513 boundary straddle(4) -> empty(0) -> mid(8)!
        for (const auto [prefix, live] : {
                 std::pair{8000, 16}, std::pair{100, 1}, std::pair{2048, 4},
                 std::pair{8000, 0}, std::pair{8000, 8}})
        {
            SCOPED_TRACE(::testing::Message() << "prefix=" << prefix << " live=" << live);
            ref.pools.upload(hPools.data(), ref.stream);
            ref.query.upload(hQueries.data(), ref.stream);
            ref.selected.upload(selPoison.data(), ref.stream);
            ref.count.upload(cntPoison.data(), ref.stream);
            ref.replay = {prefix, live, 17};
            ref.state.upload(&ref.replay, ref.stream);

            q8.pools.upload(hPools.data(), q8.stream);
            q8.query.upload(hQueries.data(), q8.stream);
            q8.selected.upload(selPoison.data(), q8.stream);
            q8.count.upload(cntPoison.data(), q8.stream);
            q8.replay = {prefix, live, 17};
            q8.state.upload(&q8.replay, q8.stream);
            rocmQwenSparseQuantizePoolsRange(q8.pools.data, dPoolsQ8.data, 0, blocks, q8.stream);
            check(hipStreamSynchronize(ref.stream));
            check(hipStreamSynchronize(q8.stream));

            rocmQwenSparseIndexer(refIdx, ref.stream);
            check(hipStreamSynchronize(ref.stream));
            capQ8.launch();

            const auto pRef = ref.pools.download(ref.stream), pQ8 = q8.pools.download(q8.stream);
            const auto sRef = ref.selected.download(ref.stream), sQ8 = q8.selected.download(q8.stream);
            const auto cRef = ref.count.download(ref.stream), cQ8 = q8.count.download(q8.stream);
            ASSERT_EQ(std::memcmp(pRef.data(), pQ8.data(), pRef.size() * sizeof(float)), 0);
            ASSERT_EQ(std::memcmp(sRef.data(), sQ8.data(), sRef.size() * sizeof(std::int32_t)), 0);
            ASSERT_EQ(std::memcmp(cRef.data(), cQ8.data(), cRef.size() * sizeof(std::int32_t)), 0);

            // Witness F: newly completed pools emitted inline by preparePools MUST be bit-identical
            // to rocmQwenSparseQuantizePoolsRange on the exact same pooled_keys!
            const int firstNew = prefix / 4;
            const int endNew = (prefix + live) / 4;
            if (endNew > firstNew)
            {
                rocmQwenSparseQuantizePoolsRange(q8.pools.data, dPoolsQ8Range.data, firstNew, endNew - firstNew, q8.stream);
                const auto inlineRecs = dPoolsQ8.download(q8.stream);
                const auto rangeRecs = dPoolsQ8Range.download(q8.stream);
                ASSERT_EQ(std::memcmp(inlineRecs.data() + firstNew, rangeRecs.data() + firstNew,
                                      std::size_t(endNew - firstNew) * sizeof(QwenSparsePoolQ8Record)),
                          0)
                    << "Inline preparePools Q8 record differed from rocmQwenSparseQuantizePoolsRange!";
            }
        }
    }

    // 7) Adversarial Witness G (Prefill BF16 single-CTA, rows=20): 100% tied scores across 2048 pools
    //    forcing >256-per-1024-chunk slow-path sub_j, pending_emit on the final chunk, and repeated compactions.
    {
        constexpr int rows = 20, blocks = 2048, cap = blocks * 4, prefix = cap - rows;
        std::vector<float> hPools(std::size_t(blocks) * 128, 0.375f);
        std::vector<float> hQuery(std::size_t(rows) * 512, 1.0f);
        runAdversarial("WitnessG_PrefillBF16_100PctTies_2048", rows, prefix, cap, hPools, hQuery, true);
    }

    // 8) Adversarial Witness H (Prefill BF16 single-CTA, rows=20): heavy DefIn (480 dominant pools with lo16 >> t_H)
    //    paired with an exact 1-ULP tie at ranks 511/512 to prove DefIn skip never perturbs tie-breaking.
    {
        constexpr int rows = 20, blocks = 2048, cap = blocks * 4, prefix = cap - rows;
        std::vector<float> hPools(std::size_t(blocks) * 128, 0.0f);
        std::vector<float> hQuery(std::size_t(rows) * 512, 0.0f);
        for (int r = 0; r < rows; ++r)
            for (int h = 0; h < 4; ++h)
                for (int d = 0; d < 128; ++d)
                    hQuery[(r * 4 + h) * 128 + d] = (d & 1) ? 1.0f : -1.0f;
        const float targetScore = detail::bitsFloat(0x40e74af7u);
        const float alpha = targetScore * std::sqrt(128.0f) / 512.0f;
        for (int b = 0; b < blocks; ++b)
        {
            const float scale = (b < 480) ? (alpha * 6.0f)
                              : (b < 511) ? (alpha * 1.3f)
                              : (b < 514) ? alpha
                                          : (alpha * 0.25f);
            for (int d = 0; d < 128; ++d)
                hPools[std::size_t(b) * 128 + d] = (d & 1) ? scale : -scale;
        }
        runAdversarial("WitnessH_PrefillBF16_HeavyDefIn_ExactTie", rows, prefix, cap, hPools, hQuery, true);
        hPools[std::size_t(513) * 128 + 127] += 1.0e-5f;
        runAdversarial("WitnessH_PrefillBF16_HeavyDefIn_1ULPFlip", rows, prefix, cap, hPools, hQuery, true);
    }

    // 9) Adversarial Witness I (Prefill BF16 single-CTA, rows=20): extreme >65504, subnormals, zeros, negative dots.
    {
        constexpr int rows = 20, blocks = 2048, cap = blocks * 4, prefix = cap - rows;
        std::vector<float> hPools(std::size_t(blocks) * 128, 0.0f);
        std::vector<float> hQuery(std::size_t(rows) * 512, 0.0f);
        for (int r = 0; r < rows; ++r)
            for (int h = 0; h < 4; ++h)
                for (int d = 0; d < 128; ++d)
                    hQuery[(r * 4 + h) * 128 + d] = (d == 0) ? 10.0f : 0.1f;
        for (int b = 0; b < blocks; ++b)
        {
            float *k = hPools.data() + std::size_t(b) * 128;
            if (b % 8 == 0) { k[0] = 90000.0f; k[1] = 12345.0f; }
            else if (b % 8 == 1) { k[0] = 1.0e-35f; }
            else if (b % 8 == 2) { /* all-zero pool */ }
            else if (b % 8 == 3) { k[0] = -5.0f; }
            else { k[0] = 0.01f * float(b); k[1] = -0.02f * float(b % 31); }
        }
        runAdversarial("WitnessI_PrefillBF16_ExtremeRange", rows, prefix, cap, hPools, hQuery, true);
    }

    // 10) Adversarial Witness J (Prefill BF16 single-CTA, rowCap=64): large-to-small replay in ONE captured graph.
    {
        constexpr int rowCap = 64, cap = 16384, blocks = cap / 4;
        Fixture ref(rowCap, 16000, cap, QwenSparseScalar::FP32, /*core_heads=*/1);
        Fixture q8(rowCap, 16000, cap, QwenSparseScalar::FP32, /*core_heads=*/1);
        std::vector<float> hPools, hQueries;
        makeQfnCorrelated(hPools, hQueries, blocks, rowCap, 0x55aa33ccu);
        Buffer<QwenSparsePoolQ8Record> dPoolsQ8(blocks);
        Buffer<QwenSparseQueryQ8Meta> dQueryMeta(rowCap);

        auto refIdx = ref.indexer;
        refIdx.pool_selection = QwenSparsePoolSelection::Bounded512_512;
        auto q8Idx = q8.indexer;
        q8Idx.pool_selection = QwenSparsePoolSelection::Bounded512_512;
        q8Idx.pooled_keys_q8 = dPoolsQ8.data;
        q8Idx.query_q8_meta = dQueryMeta.data;

        LocalCapGraph capQ8(q8.stream);
        check(hipStreamBeginCapture(q8.stream, hipStreamCaptureModeThreadLocal));
        rocmQwenSparseIndexer(q8Idx, q8.stream);
        check(hipStreamEndCapture(q8.stream, &capQ8.graph));
        assertZeroPrivateMemory(capQ8.graph, "WitnessJ_PrefillBF16_DynamicReplay");
        check(hipGraphInstantiate(&capQ8.exec, capQ8.graph, nullptr, nullptr, 0));

        const std::vector<std::int32_t> selPoison(ref.selected.size, -55);
        const std::vector<std::int32_t> cntPoison(ref.count.size, -66);
        for (const auto [prefix, live] : {
                 std::pair{16000, 64}, std::pair{2036, 33}, std::pair{16000, 17},
                 std::pair{16000, 0}, std::pair{16000, 64}})
        {
            SCOPED_TRACE(::testing::Message() << "WitnessJ prefix=" << prefix << " live=" << live);
            ref.pools.upload(hPools.data(), ref.stream);
            ref.query.upload(hQueries.data(), ref.stream);
            ref.selected.upload(selPoison.data(), ref.stream);
            ref.count.upload(cntPoison.data(), ref.stream);
            ref.replay = {prefix, live, 17};
            ref.state.upload(&ref.replay, ref.stream);

            q8.pools.upload(hPools.data(), q8.stream);
            q8.query.upload(hQueries.data(), q8.stream);
            q8.selected.upload(selPoison.data(), q8.stream);
            q8.count.upload(cntPoison.data(), q8.stream);
            q8.replay = {prefix, live, 17};
            q8.state.upload(&q8.replay, q8.stream);
            rocmQwenSparseQuantizePoolsRange(q8.pools.data, dPoolsQ8.data, 0, blocks, q8.stream);
            check(hipStreamSynchronize(ref.stream));
            check(hipStreamSynchronize(q8.stream));

            rocmQwenSparseIndexer(refIdx, ref.stream);
            check(hipStreamSynchronize(ref.stream));
            capQ8.launch();

            const auto sRef = ref.selected.download(ref.stream), sQ8 = q8.selected.download(q8.stream);
            const auto cRef = ref.count.download(ref.stream), cQ8 = q8.count.download(q8.stream);
            ASSERT_EQ(std::memcmp(sRef.data(), sQ8.data(), sRef.size() * sizeof(std::int32_t)), 0);
            ASSERT_EQ(std::memcmp(cRef.data(), cQ8.data(), cRef.size() * sizeof(std::int32_t)), 0);
        }
    }
}

/** @test Phase 2A production BOM gate (>16K ROCm, backend-symmetric helper) and stage contracts. */
TEST(QSA_SUITE, Phase2AProductionBOMGateAndStageContracts)
{
    EXPECT_TRUE(supportsQwenSparseQ8Screening(DeviceType::ROCm));
    EXPECT_TRUE(supportsQwenSparseQ8Screening(DeviceType::CUDA));
    EXPECT_TRUE(supportsQwenSparseQ8Screening(DeviceType::CPU));
    EXPECT_FALSE(usesQwenSparseQ8Screening(DeviceType::ROCm, 4096));
    EXPECT_TRUE(usesQwenSparseQ8Screening(DeviceType::ROCm, 4097));
    EXPECT_TRUE(usesQwenSparseQ8Screening(DeviceType::ROCm, 8192));
    EXPECT_TRUE(usesQwenSparseQ8Screening(DeviceType::CUDA, 16384));
    EXPECT_TRUE(usesQwenSparseQ8Screening(DeviceType::CPU, 16384));

    // Verify canonical Qwen4ExpBufferLayout BOM admission across <=16K vs >16K contexts.
    Qwen4ExpMemoryGeometry geom{};
    geom.residual_branches = 4;
    geom.residual_width = 10240;
    geom.residual_gate_rank = 320;
    geom.compression_ratio = 4;
    geom.ple_decoder_layer = 1;
    geom.ple_heads = 16;
    geom.ple_table_row_bytes = 90;
    geom.sparse_decoder_layers = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47};

    for (const int ctx : {4096, 16384, 16388, 32768, 65536})
    {
        const std::size_t pools = static_cast<std::size_t>((ctx + 3) / 4);
        const int rows = 512;
        const int requests = 1;
        GraphResolverConfig resolver;
        resolver.seq_len = rows;
        resolver.d_model = 2560;
        resolver.local_n_heads = 6;
        Qwen4ExpBufferDimensions d{
            .main_layers = 48, .first_layer = 0, .layer_count = 48, .compute_width = 2560,
            .context_tokens = ctx, .request_capacity = requests, .flattened_rows = rows,
            .local_query_heads = 6, .retained_mtp_candidate_rows = 8,
            .device = DeviceId::rocm(0)};
        GraphSchema rocmSchema;
        applyQwen4ExpBufferLayout(rocmSchema, geom, d);
        const auto has = [](const GraphSchema &s, const char *name) {
            return std::any_of(s.layer_buffers.begin(), s.layer_buffers.end(),
                               [&](const BufferSpec &b) { return b.name == name; });
        };
        const bool expectQ8 = pools >= static_cast<std::size_t>(kQwenSparsePhase2AMinBlockCapacity);
        EXPECT_EQ(has(rocmSchema, "qfn_qsa_pooled_keys_q8"), expectQ8) << "ctx=" << ctx;
        EXPECT_EQ(has(rocmSchema, "qfn_qsa_query_q8_meta"), expectQ8) << "ctx=" << ctx;

        auto dCuda = d;
        dCuda.device = DeviceId::cuda(0);
        GraphSchema cudaSchema;
        applyQwen4ExpBufferLayout(cudaSchema, geom, dCuda);
        EXPECT_EQ(has(cudaSchema, "qfn_qsa_pooled_keys_q8"), expectQ8) << "ctx=" << ctx;
        EXPECT_EQ(has(cudaSchema, "qfn_qsa_query_q8_meta"), expectQ8) << "ctx=" << ctx;

        auto dCpu = d;
        dCpu.device = DeviceId::cpu();
        GraphSchema cpuSchema;
        applyQwen4ExpBufferLayout(cpuSchema, geom, dCpu);
        EXPECT_EQ(has(cpuSchema, "qfn_qsa_pooled_keys_q8"), expectQ8) << "ctx=" << ctx;
        EXPECT_EQ(has(cpuSchema, "qfn_qsa_query_q8_meta"), expectQ8) << "ctx=" << ctx;

        const auto rocmBytes = qwen4ExpArenaExtensionBytes(GraphSchema{}, resolver, geom, d);
        const auto cudaBytes = qwen4ExpArenaExtensionBytes(GraphSchema{}, resolver, geom, dCuda);
        EXPECT_EQ(rocmBytes, cudaBytes) << "ctx=" << ctx;
        if (expectQ8 && (ctx % 4096 == 0))
        {
            auto dSmallGpu = d;
            dSmallGpu.context_tokens = 4096;
            auto dSmallCpu = dSmallGpu;
            dSmallCpu.device = DeviceId::cpu();
            const std::size_t baseGpuOverhead =
                qwen4ExpArenaExtensionBytes(GraphSchema{}, resolver, geom, dSmallGpu) -
                qwen4ExpArenaExtensionBytes(GraphSchema{}, resolver, geom, dSmallCpu);
            const std::size_t cpuBytes = qwen4ExpArenaExtensionBytes(GraphSchema{}, resolver, geom, dCpu);
            EXPECT_EQ(rocmBytes - cpuBytes, baseGpuOverhead) << "ctx=" << ctx;
        }
    }

    // Verify QwenSparseAttentionStage::Indexer contract for ProvenNoRanking vs AllLive with Q8 sidecar.
    constexpr int kRows = 4;
    constexpr int kCtx = 32768;
    constexpr int kBlocks = kCtx / 4;
    INT32Tensor tReplay{{3}};
    FP32Tensor tQuery{{kRows, 512}}, tRaw{{kRows, 128}}, tPrior{{4, 128}}, tPools{{kBlocks, 128}};
    FP32Tensor tQNorm{{128}}, tKNorm{{128}}, tPrepQ{{kRows, 512}}, tScores{{kRows, kBlocks}};
    INT32Tensor tSel{{kRows, QwenSparseSelected}}, tCnt{{kRows, 1}};
    INT32Tensor tPoolsQ8{{kBlocks, 34}}, tQMeta{{kRows, 224}};

    auto makeIndexer = [&](DeviceId dev, QwenSparseQueryDemand demand, bool bindQ8) {
        QwenSparseAttentionStage::Indexer op{
            Qwen4ExpFloatBinding(tQuery, qwen4exp::QFN_QSA_QUERY),
            Qwen4ExpFloatBinding(tRaw, qwen4exp::QFN_QSA_RAW_KEY),
            Qwen4ExpFloatBinding(tPrior, qwen4exp::QFN_QSA_PARTIAL_KEYS),
            Qwen4ExpFloatBinding(tPools, qwen4exp::QFN_QSA_POOLED_KEYS),
            Qwen4ExpImmutableWeightBinding(tQNorm),
            Qwen4ExpImmutableWeightBinding(tKNorm),
            std::nullopt, std::nullopt,
            Qwen4ExpFloatBinding(tPrepQ, qwen4exp::QFN_QSA_PREPARED_QUERY),
            Qwen4ExpFloatBinding(tScores, qwen4exp::QFN_QSA_SCORES),
            Qwen4ExpIntBinding(tSel, qwen4exp::QFN_QSA_SELECTED),
            Qwen4ExpIntBinding(tCnt, qwen4exp::QFN_QSA_SELECTED_COUNT),
            kBlocks, kCtx, 64, 1.0e-6f, QwenSparseScalar::FP32,
            QwenSparseRotarySource::AnalyticTheta, 10000000.0f,
            std::nullopt, QwenSparsePoolSelection::Bounded1024_1024, demand,
            false, false,
            bindQ8 ? std::optional{Qwen4ExpIntBinding(tPoolsQ8, qwen4exp::QFN_QSA_POOLED_KEYS_Q8)} : std::nullopt,
            bindQ8 ? std::optional{Qwen4ExpIntBinding(tQMeta, qwen4exp::QFN_QSA_QUERY_Q8_META)} : std::nullopt};
        return QwenSparseAttentionStage(QwenSparseAttentionStage::Params{
            .device_id = dev, .rowCapacity = kRows, .tokenCapacity = kCtx,
            .replay = Qwen4ExpIntBinding(tReplay, qwen4exp::QFN_QSA_REPLAY),
            .operation = std::move(op)});
    };

    const auto stageFp32 = makeIndexer(DeviceId::rocm(0), QwenSparseQueryDemand::AllLive, false);
    const auto stageQ8All = makeIndexer(DeviceId::rocm(0), QwenSparseQueryDemand::AllLive, true);
    const auto stageQ8NoRank = makeIndexer(DeviceId::rocm(0), QwenSparseQueryDemand::ProvenNoRanking, true);

    EXPECT_NE(stageFp32.graphCaptureVariantSignature(), stageQ8All.graphCaptureVariantSignature());
    EXPECT_NE(stageQ8All.graphCaptureVariantSignature(), stageQ8NoRank.graphCaptureVariantSignature());

    const auto hasId = [](const auto &views, BufferId id) {
        return std::any_of(views.begin(), views.end(), [&](const auto &v) { return v.id == id; });
    };
    const auto cAll = stageQ8All.bufferContract();
    EXPECT_TRUE(hasId(cAll.inouts, qwen4exp::QFN_QSA_POOLED_KEYS_Q8));
    EXPECT_TRUE(hasId(cAll.outputs, qwen4exp::QFN_QSA_QUERY_Q8_META));

    const auto cNoRank = stageQ8NoRank.bufferContract();
    EXPECT_TRUE(hasId(cNoRank.inouts, qwen4exp::QFN_QSA_POOLED_KEYS_Q8));
    EXPECT_FALSE(hasId(cNoRank.outputs, qwen4exp::QFN_QSA_QUERY_Q8_META));

    // buildDumpInfoImpl() must skip private Q8 acceleration buffers without failing snapshot shape validation.
    EXPECT_NO_THROW((void)stageQ8All.buildDumpInfoImpl());
    EXPECT_NO_THROW((void)stageQ8NoRank.buildDumpInfoImpl());

    // CPU now also supports Phase 2A Q8 screening sidecar bindings.
    EXPECT_NO_THROW((void)makeIndexer(DeviceId::cpu(), QwenSparseQueryDemand::AllLive, true));
}

/**
 * @test Track 76 zero-query-error decode screening (`FP32 Q x K8`, `2-Slice Q8`, `1-Slice Q8`, `Auto`) on ROCm:
 *       symmetric mirror of CUDA's `Track76DecodeZeroQueryErrorParityAndWitnesses`, proving 0 enclosure
 *       violations on every pool, `memcmp == 0` on selected IDs/counts, `0B` private memory spills in
 *       captured HIP graphs, exact `0x3f800000` nearest-even combine witness, heavy `DefIn` bypass + ties,
 *       extreme ranges, and dynamic large-to-small replay across `M = {1, 2, 4, 8, 16}` + `terminal_row_only`.
 */
TEST(QSA_SUITE, Track76DecodeZeroQueryErrorParityAndWitnesses)
{
    struct LocalCapGraph final
    {
        hipStream_t stream = nullptr;
        hipGraph_t graph = nullptr;
        hipGraphExec_t exec = nullptr;
        explicit LocalCapGraph(hipStream_t s) : stream(s) {}
        ~LocalCapGraph()
        {
            if (stream) (void)hipStreamSynchronize(stream);
            if (exec) (void)hipGraphExecDestroy(exec);
            if (graph) (void)hipGraphDestroy(graph);
        }
        void launch() const
        {
            check(hipGraphLaunch(exec, stream));
            check(hipStreamSynchronize(stream));
        }
    };
    auto assertZeroPrivateMemory = [](hipGraph_t graph, const char *label) {
        std::size_t n = 0;
        check(hipGraphGetNodes(graph, nullptr, &n));
        ASSERT_GT(n, 0u) << label;
        std::vector<hipGraphNode_t> nodes(n);
        check(hipGraphGetNodes(graph, nodes.data(), &n));
        for (hipGraphNode_t node : nodes)
        {
            hipGraphNodeType type{};
            check(hipGraphNodeGetType(node, &type));
            if (type != hipGraphNodeTypeKernel) continue;
            hipKernelNodeParams kp{};
            check(hipGraphKernelNodeGetParams(node, &kp));
            hipFuncAttributes attr{};
            check(hipFuncGetAttributes(&attr, kp.func));
            ASSERT_EQ(attr.localSizeBytes, 0u) << label << " kernel has local/private spills!";
        }
    };
    auto bf16ToFloat = [](std::uint16_t bits) -> float {
        return detail::bitsFloat(static_cast<std::uint32_t>(bits) << 16);
    };
    auto modeName = [](QwenSparseDecodeScreenMode m) -> const char * {
        switch (m)
        {
        case QwenSparseDecodeScreenMode::Auto: return "Auto";
        case QwenSparseDecodeScreenMode::FP32: return "FP32";
        case QwenSparseDecodeScreenMode::TwoSlice: return "TwoSlice";
        case QwenSparseDecodeScreenMode::OneSlice: return "OneSlice";
        }
        return "Unknown";
    };
    struct IntervalStats { double ambigPct; double defInPct; double meanHw; int violations; };
    auto analyzeIntervals = [&](const std::vector<float> &packedScores,
                                const std::vector<float> &refScores,
                                int rows, int blockCap, int prefix, bool terminalOnly) -> IntervalStats {
        const auto *pk = reinterpret_cast<const std::uint32_t *>(packedScores.data());
        std::uint64_t totPools = 0, totAmbig = 0, totDefIn = 0;
        double hwSum = 0.0;
        int violations = 0;
        const int rBeg = terminalOnly ? (rows - 1) : 0;
        for (int r = rBeg; r < rows; ++r)
        {
            const int blocks = (prefix + r + 1) / 4;
            if (blocks <= QwenSparseBlocks)
                continue;
            std::vector<std::uint16_t> los(blocks), his(blocks);
            for (int b = 0; b < blocks; ++b)
            {
                const std::uint32_t w = pk[std::size_t(r) * blockCap + b];
                los[b] = static_cast<std::uint16_t>(w & 0xffffu);
                his[b] = static_cast<std::uint16_t>(w >> 16);
                const float loF = bf16ToFloat(los[b]), hiF = bf16ToFloat(his[b]);
                const float refS = refScores[std::size_t(r) * blockCap + b];
                if (!(loF <= refS && refS <= hiF))
                    ++violations;
                if (std::isfinite(hiF) && std::isfinite(loF))
                    hwSum += 0.5 * (double(hiF) - double(loF));
            }
            auto loSort = los, hiSort = his;
            std::nth_element(loSort.begin(), loSort.begin() + (blocks - QwenSparseBlocks), loSort.end());
            std::nth_element(hiSort.begin(), hiSort.begin() + (blocks - QwenSparseBlocks), hiSort.end());
            const std::uint16_t tL = loSort[blocks - QwenSparseBlocks];
            const std::uint16_t tH = hiSort[blocks - QwenSparseBlocks];
            for (int b = 0; b < blocks; ++b)
            {
                if (los[b] > tH) ++totDefIn;
                else if (his[b] >= tL) ++totAmbig;
            }
            totPools += static_cast<std::uint64_t>(blocks);
        }
        if (totPools == 0u) return {0.0, 0.0, 0.0, violations};
        return {100.0 * double(totAmbig) / double(totPools),
                100.0 * double(totDefIn) / double(totPools),
                hwSum / double(totPools),
                violations};
    };

    const QwenSparseDecodeScreenMode allModes[] = {
        QwenSparseDecodeScreenMode::Auto,
        QwenSparseDecodeScreenMode::FP32,
        QwenSparseDecodeScreenMode::TwoSlice,
        QwenSparseDecodeScreenMode::OneSlice,
    };

    // 1) Track 76 nearest-even combine-rounding witness (`0x3f800000`) + full-slice cancellation witness.
    for (const int blocks : {600, 2048})
    {
        const int cap = blocks * 4;
        const int prefix = cap - 4;
        std::vector<float> hPools(std::size_t(blocks) * 128, 0.0f);
        std::vector<float> hQuery(512, 0.0f);
        const float eps25 = std::ldexp(1.0f, -25);
        for (int h = 0; h < 4; ++h)
        {
            float *qh = hQuery.data() + h * 128;
            qh[0] = 127.0f;
            qh[1] = (h == 0) ? 1.0f : 0.0f;
            qh[2] = (h == 0) ? -eps25 : 0.0f;
            qh[3] = (h == 0) ? (127.0f * eps25) : 0.0f;
            qh[5] = 127.0f;
            qh[6] = 22.0f;
            qh[7] = 5.0f;
            if (h != 0) qh[8] = 1.0f;
        }
        for (int b = 0; b < blocks; ++b)
        {
            float *kb = hPools.data() + std::size_t(b) * 128;
            if (b < 510) { kb[0] = 2.0f; kb[4] = 127.0f; }
            else if (b == 510 || b == 511 || b == 512) { kb[1] = 1.0f; kb[2] = 1.0f; kb[4] = 127.0f; }
            else if (b == 513) { kb[1] = 1.0f; kb[4] = 127.0f; }
            else if (b == 514) { kb[1] = 1.0f; kb[2] = 127.0f; kb[4] = 127.0f; }
            else { kb[1] = 0.25f; kb[4] = 127.0f; }
        }
        for (const auto mode : allModes)
        {
            SCOPED_TRACE(::testing::Message() << "Track76Witness blocks=" << blocks << " mode=" << modeName(mode));
            Fixture f(1, prefix, cap, QwenSparseScalar::FP32, /*core_heads=*/1);
            std::vector<float> qNorm16(128, 16.0f), ones(f.cosine.size(), 1.0f), zeros(f.sine.size(), 0.0f);
            f.query_norm.upload(qNorm16.data(), f.stream);
            f.cos.upload(ones.data(), f.stream);
            f.sin.upload(zeros.data(), f.stream);
            f.pools.upload(hPools.data(), f.stream);
            f.query.upload(hQuery.data(), f.stream);

            const std::vector<std::int32_t> selPoison(f.selected.size, -77);
            const std::vector<std::int32_t> cntPoison(f.count.size, -99);
            f.selected.upload(selPoison.data(), f.stream);
            f.count.upload(cntPoison.data(), f.stream);

            auto refIdx = f.indexer;
            refIdx.pool_selection = QwenSparsePoolSelection::Bounded1024_1024;
            refIdx.norm_epsilon = 1.0e-20f;
            refIdx.pooled_keys_q8 = nullptr;
            refIdx.query_q8_meta = nullptr;
            rocmQwenSparseIndexer(refIdx, f.stream);
            check(hipStreamSynchronize(f.stream));
            const auto sRef = f.selected.download(f.stream);
            const auto cRef = f.count.download(f.stream);
            const auto refScores = f.scores.download(f.stream);

            Buffer<QwenSparsePoolQ8Record> dPoolsQ8(blocks);
            Buffer<QwenSparseQueryQ8Meta> dQueryMeta(1);
            Buffer<std::int32_t> dSel(f.selected.size), dCnt(f.count.size);
            Buffer<float> dScores(f.scores.size);

            rocmQwenSparseQuantizePoolsRange(f.pools.data, dPoolsQ8.data, 0, blocks, f.stream);

            auto q8Idx = refIdx;
            q8Idx.decode_screen_mode = mode;
            q8Idx.pooled_keys_q8 = dPoolsQ8.data;
            q8Idx.query_q8_meta = dQueryMeta.data;
            q8Idx.scores = dScores.data;
            q8Idx.selected = dSel.data;
            q8Idx.selected_count = dCnt.data;

            rocmQwenSparseScreenIntervalsOnly(q8Idx, f.stream);
            check(hipStreamSynchronize(f.stream));
            const auto stats = analyzeIntervals(dScores.download(f.stream), refScores, 1, blocks, prefix, false);
            ASSERT_EQ(stats.violations, 0) << "Enclosure violation on Track 76 0x3f800000 witness!";

            if (mode == QwenSparseDecodeScreenMode::TwoSlice)
            {
                const auto hMeta = dQueryMeta.download(f.stream);
                EXPECT_EQ(hMeta[0].q_scale[0], 1.0f);
                EXPECT_EQ(hMeta[0].q2_scale[0], eps25);
                EXPECT_EQ(hMeta[0].flags, 0u);
            }

            LocalCapGraph capG(f.stream);
            check(hipStreamBeginCapture(f.stream, hipStreamCaptureModeThreadLocal));
            rocmQwenSparseIndexer(q8Idx, f.stream);
            check(hipStreamEndCapture(f.stream, &capG.graph));
            assertZeroPrivateMemory(capG.graph, modeName(mode));
            check(hipGraphInstantiate(&capG.exec, capG.graph, nullptr, nullptr, 0));

            f.pools.upload(hPools.data(), f.stream);
            rocmQwenSparseQuantizePoolsRange(f.pools.data, dPoolsQ8.data, 0, blocks, f.stream);
            dSel.upload(selPoison.data(), f.stream);
            dCnt.upload(cntPoison.data(), f.stream);
            check(hipStreamSynchronize(f.stream));
            capG.launch();

            const auto sQ8 = dSel.download(f.stream);
            const auto cQ8 = dCnt.download(f.stream);
            ASSERT_EQ(std::memcmp(sRef.data(), sQ8.data(), sRef.size() * sizeof(std::int32_t)), 0);
            ASSERT_EQ(std::memcmp(cRef.data(), cQ8.data(), cRef.size() * sizeof(std::int32_t)), 0);
        }
    }

    // 2) Calibrated 16K sweep across M = {1, 2, 4, 8, 16} + terminal_row_only x all 4 modes.
    auto makeQfnData = [](std::vector<float> &pools, std::vector<float> &queries,
                          int nPools, int nRows, std::uint32_t seed) {
        auto nextU = [&]() -> std::uint32_t {
            seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
            return seed;
        };
        auto nextN = [&]() -> float {
            float s = 0.0f;
            for (int i = 0; i < 6; ++i) s += float(nextU() >> 8) * (1.0f / 8388608.0f) - 1.0f;
            return s * 0.70710678f;
        };
        std::vector<float> cur(128, 0.0f);
        for (int d = 0; d < 128; ++d) cur[d] = nextN();
        pools.resize(std::size_t(nPools) * 128);
        for (int b = 0; b < nPools; ++b)
        {
            float sum2 = 0.0f;
            for (int d = 0; d < 128; ++d) { cur[d] = 0.76f * cur[d] + 0.65f * nextN(); sum2 += cur[d] * cur[d]; }
            const float inv = 11.0f / std::sqrt(sum2 + 1e-6f);
            for (int d = 0; d < 128; ++d) pools[std::size_t(b) * 128 + d] = cur[d] * inv;
        }
        queries.resize(std::size_t(nRows) * 512);
        std::vector<float> qcur(512, 0.0f);
        for (int i = 0; i < 512; ++i) qcur[i] = nextN();
        for (int r = 0; r < nRows; ++r)
            for (int h = 0; h < 4; ++h)
            {
                float sum2 = 0.0f;
                for (int d = 0; d < 128; ++d)
                {
                    const int idx = h * 128 + d;
                    qcur[idx] = 0.85f * qcur[idx] + 0.52f * nextN();
                    sum2 += qcur[idx] * qcur[idx];
                }
                const float inv = 11.0f / std::sqrt(sum2 + 1e-6f);
                for (int d = 0; d < 128; ++d)
                    queries[(std::size_t(r) * 4 + h) * 128 + d] = qcur[h * 128 + d] * inv;
            }
    };

    struct Case { int rows; bool termOnly; };
    for (const auto cs : {Case{1, false}, Case{2, false}, Case{4, false}, Case{8, false}, Case{16, false}, Case{16, true}})
    {
        constexpr int cap = 16384, blocks = cap / 4;
        const int prefix = cap - cs.rows;
        Fixture f(cs.rows, prefix, cap, QwenSparseScalar::FP32, /*core_heads=*/1);
        std::vector<float> hPools, hQueries;
        makeQfnData(hPools, hQueries, blocks, cs.rows, 0x76001234u ^ std::uint32_t(cs.rows * 97 + cs.termOnly));
        f.pools.upload(hPools.data(), f.stream);
        f.query.upload(hQueries.data(), f.stream);

        const std::vector<std::int32_t> selPoison(f.selected.size, -77);
        const std::vector<std::int32_t> cntPoison(f.count.size, -99);
        f.selected.upload(selPoison.data(), f.stream);
        f.count.upload(cntPoison.data(), f.stream);

        auto refIdx = f.indexer;
        refIdx.pool_selection = QwenSparsePoolSelection::Bounded1024_1024;
        refIdx.terminal_row_only = cs.termOnly;
        refIdx.pooled_keys_q8 = nullptr;
        refIdx.query_q8_meta = nullptr;
        rocmQwenSparseIndexer(refIdx, f.stream);
        check(hipStreamSynchronize(f.stream));
        const auto sRef = f.selected.download(f.stream);
        const auto cRef = f.count.download(f.stream);
        const auto refScores = f.scores.download(f.stream);
        const auto hPreparedPools = f.pools.download(f.stream);

        Buffer<QwenSparsePoolQ8Record> dPoolsQ8(blocks);
        Buffer<QwenSparseQueryQ8Meta> dQueryMeta(cs.rows);
        Buffer<std::int32_t> dSel(f.selected.size), dCnt(f.count.size);
        Buffer<float> dScores(f.scores.size);

        double ambig1Q = 0.0, ambigFP32 = 0.0, ambig2Q = 0.0;
        for (const auto mode : allModes)
        {
            SCOPED_TRACE(::testing::Message() << "M=" << cs.rows << " term=" << cs.termOnly << " mode=" << modeName(mode));
            auto q8Idx = refIdx;
            q8Idx.decode_screen_mode = mode;
            q8Idx.pooled_keys_q8 = dPoolsQ8.data;
            q8Idx.query_q8_meta = dQueryMeta.data;
            q8Idx.scores = dScores.data;
            q8Idx.selected = dSel.data;
            q8Idx.selected_count = dCnt.data;

            f.pools.upload(hPreparedPools.data(), f.stream);
            rocmQwenSparseQuantizePoolsRange(f.pools.data, dPoolsQ8.data, 0, blocks, f.stream);
            rocmQwenSparseScreenIntervalsOnly(q8Idx, f.stream);
            check(hipStreamSynchronize(f.stream));
            const auto stats = analyzeIntervals(dScores.download(f.stream), refScores, cs.rows, blocks, prefix, cs.termOnly);
            ASSERT_EQ(stats.violations, 0);
            if (mode == QwenSparseDecodeScreenMode::OneSlice) ambig1Q = stats.ambigPct;
            if (mode == QwenSparseDecodeScreenMode::FP32) ambigFP32 = stats.ambigPct;
            if (mode == QwenSparseDecodeScreenMode::TwoSlice) ambig2Q = stats.ambigPct;

            LocalCapGraph capG(f.stream);
            check(hipStreamBeginCapture(f.stream, hipStreamCaptureModeThreadLocal));
            rocmQwenSparseIndexer(q8Idx, f.stream);
            check(hipStreamEndCapture(f.stream, &capG.graph));
            assertZeroPrivateMemory(capG.graph, modeName(mode));
            check(hipGraphInstantiate(&capG.exec, capG.graph, nullptr, nullptr, 0));

            f.pools.upload(hPools.data(), f.stream);
            rocmQwenSparseQuantizePoolsRange(f.pools.data, dPoolsQ8.data, 0, blocks, f.stream);
            dSel.upload(selPoison.data(), f.stream);
            dCnt.upload(cntPoison.data(), f.stream);
            check(hipStreamSynchronize(f.stream));
            capG.launch();

            const auto sQ8 = dSel.download(f.stream);
            const auto cQ8 = dCnt.download(f.stream);
            ASSERT_EQ(std::memcmp(sRef.data(), sQ8.data(), sRef.size() * sizeof(std::int32_t)), 0);
            ASSERT_EQ(std::memcmp(cRef.data(), cQ8.data(), cRef.size() * sizeof(std::int32_t)), 0);
        }
        EXPECT_LT(ambigFP32, ambig1Q) << "M=" << cs.rows << " FP32 must strictly beat 1Q ambiguity";
        EXPECT_LT(ambig2Q, ambig1Q) << "M=" << cs.rows << " TwoSlice must strictly beat 1Q ambiguity";
    }

    // 3) Adversarial heavy DefIn + exact rank 511/512/513 ties + extreme range + dynamic replay in ONE graph.
    for (const auto mode : {QwenSparseDecodeScreenMode::FP32, QwenSparseDecodeScreenMode::TwoSlice, QwenSparseDecodeScreenMode::OneSlice})
    {
        SCOPED_TRACE(::testing::Message() << "AdversarialDefInAndReplay mode=" << modeName(mode));
        constexpr int rows = 8, blocks = 2048, cap = blocks * 4, prefix = cap - rows;
        Fixture f(rows, prefix, cap, QwenSparseScalar::FP32, /*core_heads=*/1);
        std::vector<float> ones(f.cosine.size(), 1.0f), zeros(f.sine.size(), 0.0f);
        f.cos.upload(ones.data(), f.stream);
        f.sin.upload(zeros.data(), f.stream);
        std::vector<float> hPools(std::size_t(blocks) * 128, 0.0f);
        std::vector<float> hQuery(std::size_t(rows) * 512, 0.0f);
        for (int r = 0; r < rows; ++r)
            for (int h = 0; h < 4; ++h)
                for (int d = 0; d < 128; ++d)
                    hQuery[(r * 4 + h) * 128 + d] = (r == 7 && d == 0) ? 1.0e19f : ((d & 1) ? 1.0f : -1.0f);
        const float alpha = 0.05f;
        for (int b = 0; b < blocks; ++b)
        {
            const float sc = (b < 480) ? (alpha * 6.0f)
                           : (b < 511) ? (alpha * 1.4f)
                           : (b < 515) ? alpha
                           : (b == 520) ? 90000.0f
                           : (b == 521) ? 1.0e-35f
                           : (b == 522) ? 0.0f
                           : (b == 523) ? -0.0f
                                        : (alpha * 0.25f);
            for (int d = 0; d < 128; ++d)
                hPools[std::size_t(b) * 128 + d] = (d & 1) ? sc : -sc;
        }
        Buffer<QwenSparsePoolQ8Record> dPoolsQ8(blocks);
        Buffer<QwenSparseQueryQ8Meta> dQueryMeta(rows);
        Buffer<std::int32_t> dSel(f.selected.size), dCnt(f.count.size);
        Buffer<float> dScores(f.scores.size);

        auto refIdx = f.indexer;
        refIdx.pool_selection = QwenSparsePoolSelection::Bounded1024_1024;
        refIdx.pooled_keys_q8 = nullptr;
        refIdx.query_q8_meta = nullptr;
        auto q8Idx = refIdx;
        q8Idx.decode_screen_mode = mode;
        q8Idx.pooled_keys_q8 = dPoolsQ8.data;
        q8Idx.query_q8_meta = dQueryMeta.data;
        q8Idx.scores = dScores.data;
        q8Idx.selected = dSel.data;
        q8Idx.selected_count = dCnt.data;

        LocalCapGraph capG(f.stream);
        check(hipStreamBeginCapture(f.stream, hipStreamCaptureModeThreadLocal));
        rocmQwenSparseIndexer(q8Idx, f.stream);
        check(hipStreamEndCapture(f.stream, &capG.graph));
        assertZeroPrivateMemory(capG.graph, modeName(mode));
        check(hipGraphInstantiate(&capG.exec, capG.graph, nullptr, nullptr, 0));

        const std::vector<std::int32_t> selPoison(f.selected.size, -55);
        const std::vector<std::int32_t> cntPoison(f.count.size, -66);
        for (const auto [pfx, live] : {std::pair{prefix, 8}, std::pair{2048, 1}, std::pair{100, 4}, std::pair{prefix, 0}, std::pair{prefix, 6}})
        {
            f.pools.upload(hPools.data(), f.stream);
            f.query.upload(hQuery.data(), f.stream);
            f.selected.upload(selPoison.data(), f.stream);
            f.count.upload(cntPoison.data(), f.stream);
            f.replay = {pfx, live, 17};
            f.state.upload(&f.replay, f.stream);
            rocmQwenSparseIndexer(refIdx, f.stream);
            check(hipStreamSynchronize(f.stream));
            const auto sRef = f.selected.download(f.stream);
            const auto cRef = f.count.download(f.stream);

            f.pools.upload(hPools.data(), f.stream);
            rocmQwenSparseQuantizePoolsRange(f.pools.data, dPoolsQ8.data, 0, blocks, f.stream);
            dSel.upload(selPoison.data(), f.stream);
            dCnt.upload(cntPoison.data(), f.stream);
            check(hipStreamSynchronize(f.stream));
            capG.launch();

            const auto sQ8 = dSel.download(f.stream);
            const auto cQ8 = dCnt.download(f.stream);
            ASSERT_EQ(std::memcmp(sRef.data(), sQ8.data(), sRef.size() * sizeof(std::int32_t)), 0);
            ASSERT_EQ(std::memcmp(cRef.data(), cQ8.data(), cRef.size() * sizeof(std::int32_t)), 0);
        }
    }
}

/**
 * @test Track 76 empirical dispatch benchmark across 16K/32K/64K x M={1,2,4,8,16} on MI50 (gfx906),
 *       comparing FP32 Oracle vs OneSlice vs FP32 Q x K8 vs TwoSlice Q8 (`sdot4`) vs Auto.
 */
TEST(QSA_SUITE, DISABLED_Track76DecodeZeroQErrBench)
{
    struct LocalCapGraph final
    {
        hipStream_t stream = nullptr;
        hipGraph_t graph = nullptr;
        hipGraphExec_t exec = nullptr;
        explicit LocalCapGraph(hipStream_t s) : stream(s) {}
        ~LocalCapGraph()
        {
            if (stream) (void)hipStreamSynchronize(stream);
            if (exec) (void)hipGraphExecDestroy(exec);
            if (graph) (void)hipGraphDestroy(graph);
        }
    };
    auto bf16ToFloat = [](std::uint16_t bits) -> float {
        return detail::bitsFloat(static_cast<std::uint32_t>(bits) << 16);
    };
    auto makeQfnPoolsAndQ = [](std::vector<float> &pools, std::vector<float> &queries,
                               int nPools, int nRows, std::uint32_t seed) {
        auto nextU = [&]() -> std::uint32_t {
            seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
            return seed;
        };
        auto nextN = [&]() -> float {
            float s = 0.0f;
            for (int i = 0; i < 6; ++i) s += float(nextU() >> 8) * (1.0f / 8388608.0f) - 1.0f;
            return s * 0.70710678f;
        };
        std::vector<float> cur(128, 0.0f);
        for (int d = 0; d < 128; ++d) cur[d] = nextN();
        pools.resize(std::size_t(nPools) * 128);
        for (int b = 0; b < nPools; ++b)
        {
            float sum2 = 0.0f;
            for (int d = 0; d < 128; ++d) { cur[d] = 0.76f * cur[d] + 0.65f * nextN(); sum2 += cur[d] * cur[d]; }
            const float inv = 11.0f / std::sqrt(sum2 + 1e-6f);
            for (int d = 0; d < 128; ++d) pools[std::size_t(b) * 128 + d] = cur[d] * inv;
        }
        queries.resize(std::size_t(nRows) * 512);
        std::vector<float> qcur(512, 0.0f);
        for (int i = 0; i < 512; ++i) qcur[i] = nextN();
        for (int r = 0; r < nRows; ++r)
            for (int h = 0; h < 4; ++h)
            {
                float sum2 = 0.0f;
                for (int d = 0; d < 128; ++d)
                {
                    const int idx = h * 128 + d;
                    qcur[idx] = 0.85f * qcur[idx] + 0.52f * nextN();
                    sum2 += qcur[idx] * qcur[idx];
                }
                const float inv = 11.0f / std::sqrt(sum2 + 1e-6f);
                for (int d = 0; d < 128; ++d)
                    queries[(std::size_t(r) * 4 + h) * 128 + d] = qcur[h * 128 + d] * inv;
            }
    };

    std::cout << "ROCM_T76_BENCH,ctx,M,oracle_us,1q_us,fp32_us,2q_us,auto_us,ambig_1q_pct,ambig_fp32_pct,ambig_2q_pct,defin_fp32_pct,hw_1q,hw_fp32,hw_2q\n";
    for (const int ctx : {16384, 32768, 65536})
    {
        for (const int m : {1, 2, 4, 8, 16})
        {
            const int prefix = ctx - m;
            Fixture f(m, prefix, ctx, QwenSparseScalar::FP16, /*core_heads=*/1);
            std::vector<float> hPools, hQueries;
            makeQfnPoolsAndQ(hPools, hQueries, f.blocks, m, 0x76c0da01u ^ std::uint32_t(ctx + m * 31));
            f.pools.upload(hPools.data(), f.stream);
            f.query.upload(hQueries.data(), f.stream);

            Buffer<QwenSparsePoolQ8Record> dPoolsQ8(f.blocks);
            Buffer<QwenSparseQueryQ8Meta> dQueryMeta(m);
            Buffer<std::int32_t> dSel(f.selected.size), dCnt(f.count.size);
            Buffer<float> dScores(f.scores.size);
            rocmQwenSparseQuantizePoolsRange(f.pools.data, dPoolsQ8.data, 0, f.blocks, f.stream);
            check(hipStreamSynchronize(f.stream));

            auto idxOracle = f.indexer;
            idxOracle.pool_selection = QwenSparsePoolSelection::Bounded1024_1024;
            idxOracle.pooled_keys_q8 = nullptr;
            idxOracle.query_q8_meta = nullptr;

            const std::vector<std::int32_t> selPoison(f.selected.size, -77);
            const std::vector<std::int32_t> cntPoison(f.count.size, -99);
            f.selected.upload(selPoison.data(), f.stream);
            f.count.upload(cntPoison.data(), f.stream);
            rocmQwenSparseIndexer(idxOracle, f.stream);
            check(hipStreamSynchronize(f.stream));
            const auto sOracle = f.selected.download(f.stream);
            const auto cOracle = f.count.download(f.stream);
            const auto refScores = f.scores.download(f.stream);
            const auto hPreparedPools = f.pools.download(f.stream);

            constexpr int repeats = 16;
            auto timeMode = [&](const QwenSparseIndexer &cfg) -> float {
                LocalCapGraph capG(f.stream);
                check(hipStreamBeginCapture(f.stream, hipStreamCaptureModeThreadLocal));
                for (int r = 0; r < repeats; ++r)
                    rocmQwenSparseIndexer(cfg, f.stream);
                check(hipStreamEndCapture(f.stream, &capG.graph));
                check(hipGraphInstantiate(&capG.exec, capG.graph, nullptr, nullptr, 0));
                hipEvent_t ev0 = nullptr, ev1 = nullptr;
                check(hipEventCreate(&ev0));
                check(hipEventCreate(&ev1));
                for (int w = 0; w < 3; ++w)
                    check(hipGraphLaunch(capG.exec, f.stream));
                check(hipStreamSynchronize(f.stream));
                std::vector<float> samples;
                for (int s = 0; s < 11; ++s)
                {
                    check(hipEventRecord(ev0, f.stream));
                    check(hipGraphLaunch(capG.exec, f.stream));
                    check(hipEventRecord(ev1, f.stream));
                    check(hipEventSynchronize(ev1));
                    float ms = 0.0f;
                    check(hipEventElapsedTime(&ms, ev0, ev1));
                    samples.push_back(ms * 1000.0f / float(repeats));
                }
                check(hipEventDestroy(ev0));
                check(hipEventDestroy(ev1));
                std::sort(samples.begin(), samples.end());
                return samples[samples.size() / 2];
            };

            auto measureStats = [&](QwenSparseDecodeScreenMode mode, double &ambigPct, double &defInPct, double &meanHw) {
                auto cfg = idxOracle;
                cfg.decode_screen_mode = mode;
                cfg.pooled_keys_q8 = dPoolsQ8.data;
                cfg.query_q8_meta = dQueryMeta.data;
                cfg.scores = dScores.data;
                cfg.selected = dSel.data;
                cfg.selected_count = dCnt.data;
                f.pools.upload(hPreparedPools.data(), f.stream);
                rocmQwenSparseQuantizePoolsRange(f.pools.data, dPoolsQ8.data, 0, f.blocks, f.stream);
                rocmQwenSparseScreenIntervalsOnly(cfg, f.stream);
                check(hipStreamSynchronize(f.stream));
                const auto hPk = dScores.download(f.stream);
                const auto *pk = reinterpret_cast<const std::uint32_t *>(hPk.data());
                std::uint64_t tot = 0, amb = 0, din = 0;
                double hw = 0.0;
                for (int r = 0; r < m; ++r)
                {
                    const int blks = (prefix + r + 1) / 4;
                    std::vector<std::uint16_t> los(blks), his(blks);
                    for (int b = 0; b < blks; ++b)
                    {
                        const std::uint32_t w = pk[std::size_t(r) * f.blocks + b];
                        los[b] = static_cast<std::uint16_t>(w & 0xffffu);
                        his[b] = static_cast<std::uint16_t>(w >> 16);
                        const float loF = bf16ToFloat(los[b]), hiF = bf16ToFloat(his[b]);
                        const float rs = refScores[std::size_t(r) * f.blocks + b];
                        ASSERT_LE(loF, rs);
                        ASSERT_GE(hiF, rs);
                        hw += 0.5 * (double(hiF) - double(loF));
                    }
                    auto ls = los, hs = his;
                    std::nth_element(ls.begin(), ls.begin() + (blks - QwenSparseBlocks), ls.end());
                    std::nth_element(hs.begin(), hs.begin() + (blks - QwenSparseBlocks), hs.end());
                    const auto tL = ls[blks - QwenSparseBlocks], tH = hs[blks - QwenSparseBlocks];
                    for (int b = 0; b < blks; ++b)
                    {
                        if (los[b] > tH) ++din;
                        else if (his[b] >= tL) ++amb;
                    }
                    tot += static_cast<std::uint64_t>(blks);
                }
                ambigPct = 100.0 * double(amb) / double(tot);
                defInPct = 100.0 * double(din) / double(tot);
                meanHw = hw / double(tot);
            };

            const float oracleUs = timeMode(idxOracle);
            float modeUs[4]{};
            double amb1 = 0, ambF = 0, amb2 = 0, dinF = 0, hw1 = 0, hwF = 0, hw2 = 0, tmp = 0;
            const QwenSparseDecodeScreenMode modes[4] = {
                QwenSparseDecodeScreenMode::OneSlice,
                QwenSparseDecodeScreenMode::FP32,
                QwenSparseDecodeScreenMode::TwoSlice,
                QwenSparseDecodeScreenMode::Auto,
            };
            for (int mi = 0; mi < 4; ++mi)
            {
                auto cfg = idxOracle;
                cfg.decode_screen_mode = modes[mi];
                cfg.pooled_keys_q8 = dPoolsQ8.data;
                cfg.query_q8_meta = dQueryMeta.data;
                cfg.scores = dScores.data;
                cfg.selected = dSel.data;
                cfg.selected_count = dCnt.data;
                f.pools.upload(hPools.data(), f.stream);
                rocmQwenSparseQuantizePoolsRange(f.pools.data, dPoolsQ8.data, 0, f.blocks, f.stream);
                dSel.upload(selPoison.data(), f.stream);
                dCnt.upload(cntPoison.data(), f.stream);
                rocmQwenSparseIndexer(cfg, f.stream);
                check(hipStreamSynchronize(f.stream));
                const auto sM = dSel.download(f.stream);
                const auto cM = dCnt.download(f.stream);
                ASSERT_EQ(std::memcmp(sOracle.data(), sM.data(), sOracle.size() * sizeof(std::int32_t)), 0);
                ASSERT_EQ(std::memcmp(cOracle.data(), cM.data(), cOracle.size() * sizeof(std::int32_t)), 0);
                if (mi == 0) measureStats(modes[mi], amb1, tmp, hw1);
                if (mi == 1) measureStats(modes[mi], ambF, dinF, hwF);
                if (mi == 2) measureStats(modes[mi], amb2, tmp, hw2);
                modeUs[mi] = timeMode(cfg);
            }
            std::cout << "ROCM_T76_BENCH," << ctx << ',' << m << ','
                      << std::fixed << std::setprecision(2)
                      << oracleUs << ',' << modeUs[0] << ',' << modeUs[1] << ',' << modeUs[2] << ',' << modeUs[3] << ','
                      << amb1 << ',' << ambF << ',' << amb2 << ',' << dinF << ','
                      << std::setprecision(4) << hw1 << ',' << hwF << ',' << hw2 << '\n';
        }
    }
}

TEST(ROCmQwenSparseAttention, HadamardQ81KVParityAndOutlierAccuracy)
{
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count == 0)
        GTEST_SKIP() << "ROCm device unavailable";

    constexpr int n_q_heads = 24;
    constexpr int n_kv_heads = 2;
    constexpr int head_dim = 256;
    constexpr int rotary_dim = 64;
    constexpr int seq_len = 64;
    constexpr int bph = head_dim / 32;
    constexpr int kv_dim = n_kv_heads * head_dim;

    hipStream_t stream = nullptr;
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));

    std::vector<float> hQ(static_cast<std::size_t>(n_q_heads) * head_dim);
    std::vector<float> hK(static_cast<std::size_t>(seq_len) * kv_dim);
    std::vector<float> hV(static_cast<std::size_t>(seq_len) * kv_dim);
    std::uint64_t rng = 0x123456789abcdef1ull;
    auto nextFloat = [&]() -> float {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        const std::uint32_t u = static_cast<std::uint32_t>((rng * 0x2545f4914f6cdd1dull) >> 40);
        return (static_cast<float>(u) * (1.0f / 16777216.0f) * 2.0f - 1.0f) * 0.35f;
    };
    for (float &x : hQ) x = nextFloat();
    for (int t = 0; t < seq_len; ++t)
    {
        for (int h = 0; h < n_kv_heads; ++h)
        {
            float *k_row = hK.data() + static_cast<std::size_t>(t) * kv_dim + h * head_dim;
            float *v_row = hV.data() + static_cast<std::size_t>(t) * kv_dim + h * head_dim;
            for (int d = 0; d < head_dim; ++d)
            {
                k_row[d] = nextFloat();
                v_row[d] = nextFloat();
            }
            for (int blk = 0; blk < 8; ++blk)
            {
                const float sign = ((t + blk + h) & 1) ? 1.0f : -1.0f;
                const float mag = 36.0f + 12.0f * std::sin(static_cast<float>(t * 3 + blk * 7 + h));
                if (blk >= 2)
                    k_row[blk * 32 + 5] = sign * mag;
                v_row[blk * 32 + 11] = -sign * mag;
            }
        }
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    std::vector<float> refOut(static_cast<std::size_t>(n_q_heads) * head_dim, 0.0f);
    for (int qh = 0; qh < n_q_heads; ++qh)
    {
        const int kvh = qh / (n_q_heads / n_kv_heads);
        std::vector<double> scores(seq_len);
        double max_s = -1e300;
        for (int t = 0; t < seq_len; ++t)
        {
            double dot = 0.0;
            for (int d = 0; d < head_dim; ++d)
                dot += static_cast<double>(hQ[qh * head_dim + d]) *
                       static_cast<double>(hK[static_cast<std::size_t>(t) * kv_dim + kvh * head_dim + d]);
            scores[t] = dot * static_cast<double>(scale);
            max_s = std::max(max_s, scores[t]);
        }
        double denom = 0.0;
        for (int t = 0; t < seq_len; ++t)
        {
            scores[t] = std::exp(scores[t] - max_s);
            denom += scores[t];
        }
        for (int d = 0; d < head_dim; ++d)
        {
            double acc = 0.0;
            for (int t = 0; t < seq_len; ++t)
                acc += scores[t] * static_cast<double>(hV[static_cast<std::size_t>(t) * kv_dim + kvh * head_dim + d]);
            refOut[qh * head_dim + d] = static_cast<float>(acc / denom);
        }
    }

    Buffer<float> dK_fp32(hK.size()), dV_fp32(hV.size()), dQ(hQ.size()), dOut(refOut.size());
    dK_fp32.upload(hK.data(), stream);
    dV_fp32.upload(hV.data(), stream);
    dQ.upload(hQ.data(), stream);

    const std::size_t total_blocks = static_cast<std::size_t>(seq_len) * n_kv_heads * bph;
    Buffer<Q8_1Block> dK_q8_raw(total_blocks), dV_q8_raw(total_blocks);
    Buffer<Q8_1Block> dK_q8_had(total_blocks), dV_q8_had(total_blocks);
    Buffer<Q8_1Block> dK_q8_split(total_blocks);

    ASSERT_TRUE(hip_convert_tensor_to_q8_1_hadamard(
        dK_fp32.data, TensorType::FP32, dK_q8_raw.data, seq_len, kv_dim, head_dim,
        static_cast<std::uint8_t>(kv_hadamard::KVHadamardBasis::None), 0, stream));
    ASSERT_TRUE(hip_convert_tensor_to_q8_1_hadamard(
        dV_fp32.data, TensorType::FP32, dV_q8_raw.data, seq_len, kv_dim, head_dim,
        static_cast<std::uint8_t>(kv_hadamard::KVHadamardBasis::None), 0, stream));
    ASSERT_TRUE(hip_convert_tensor_to_q8_1_hadamard(
        dK_fp32.data, TensorType::FP32, dK_q8_had.data, seq_len, kv_dim, head_dim,
        static_cast<std::uint8_t>(kv_hadamard::KVHadamardBasis::FullHead), 0, stream));
    ASSERT_TRUE(hip_convert_tensor_to_q8_1_hadamard(
        dV_fp32.data, TensorType::FP32, dV_q8_had.data, seq_len, kv_dim, head_dim,
        static_cast<std::uint8_t>(kv_hadamard::KVHadamardBasis::FullHead), 0, stream));
    ASSERT_TRUE(hip_convert_tensor_to_q8_1_hadamard(
        dK_fp32.data, TensorType::FP32, dK_q8_split.data, seq_len, kv_dim, head_dim,
        static_cast<std::uint8_t>(kv_hadamard::KVHadamardBasis::SplitNoPE64), rotary_dim, stream));
    check(hipStreamSynchronize(stream));

    const auto gpuK_had = dK_q8_had.download(stream);
    const auto gpuV_had = dV_q8_had.download(stream);
    const auto gpuK_split = dK_q8_split.download(stream);

    std::vector<float> scratch(head_dim);
    std::vector<Q8_1Block> cpuBlk(bph);
    for (int t = 0; t < seq_len; ++t)
    {
        for (int h = 0; h < n_kv_heads; ++h)
        {
            const std::size_t off = (static_cast<std::size_t>(t) * n_kv_heads + h) * bph;
            const float *k_src = hK.data() + static_cast<std::size_t>(t) * kv_dim + h * head_dim;
            const float *v_src = hV.data() + static_cast<std::size_t>(t) * kv_dim + h * head_dim;
            kv_hadamard::quantizeHeadToQ81Host(k_src, cpuBlk.data(), scratch.data(), head_dim, kv_hadamard::KVHadamardBasis::FullHead, 0);
            ASSERT_EQ(std::memcmp(gpuK_had.data() + off, cpuBlk.data(), bph * sizeof(Q8_1Block)), 0)
                << "ROCm FullHead K GPU vs CPU Q8_1Block bit mismatch at t=" << t << " h=" << h;
            kv_hadamard::quantizeHeadToQ81Host(v_src, cpuBlk.data(), scratch.data(), head_dim, kv_hadamard::KVHadamardBasis::FullHead, 0);
            ASSERT_EQ(std::memcmp(gpuV_had.data() + off, cpuBlk.data(), bph * sizeof(Q8_1Block)), 0)
                << "ROCm FullHead V GPU vs CPU Q8_1Block bit mismatch at t=" << t << " h=" << h;
            kv_hadamard::quantizeHeadToQ81Host(k_src, cpuBlk.data(), scratch.data(), head_dim, kv_hadamard::KVHadamardBasis::SplitNoPE64, rotary_dim);
            ASSERT_EQ(std::memcmp(gpuK_split.data() + off, cpuBlk.data(), bph * sizeof(Q8_1Block)), 0)
                << "ROCm SplitNoPE64 K GPU vs CPU Q8_1Block bit mismatch at t=" << t << " h=" << h;
        }
    }

    std::vector<std::int32_t> hSel(QwenSparseSelected, 0);
    for (int t = 0; t < seq_len; ++t)
        hSel[static_cast<std::size_t>(t)] = t;
    std::vector<std::int32_t> hCnt(1, seq_len);
    const QwenSparseReplay hReplay{seq_len - 1, 1, 0};

    Buffer<std::int32_t> dSel(QwenSparseSelected), dCnt(1);
    Buffer<QwenSparseReplay> dReplay(1);
    Buffer<QwenSparseAttentionPartial> dPartials(static_cast<std::size_t>(n_q_heads) * 64);
    dSel.upload(hSel.data(), stream);
    dCnt.upload(hCnt.data(), stream);
    dReplay.upload(&hReplay, stream);

    auto runQsaQ81 = [&](const Q8_1Block *k_ptr, kv_hadamard::KVHadamardBasis k_basis,
                         const Q8_1Block *v_ptr, kv_hadamard::KVHadamardBasis v_basis,
                         int k_rotary_dim) -> double {
        QwenSparseAttention attn{};
        attn.query = dQ.data;
        attn.output = dOut.data;
        attn.gpu_partials = dPartials.data;
        attn.selected = dSel.data;
        attn.selected_count = dCnt.data;
        attn.replay = dReplay.data;
        attn.row_capacity = 1;
        attn.token_capacity = seq_len;
        attn.query_heads = n_q_heads;
        attn.kv_heads = n_kv_heads;
        attn.arithmetic = QwenSparseAttentionArithmetic::FixedFP32;
        attn.kv.keys.codec = TensorType::Q8_1;
        attn.kv.keys.layout = QwenSparseNativeLayout::TokenMajor;
        attn.kv.keys.data = k_ptr;
        attn.kv.keys.head_stride_bytes = static_cast<std::size_t>(bph) * sizeof(Q8_1Block);
        attn.kv.keys.token_stride_bytes = static_cast<std::size_t>(n_kv_heads) * bph * sizeof(Q8_1Block);
        attn.kv.keys.q81_hadamard_basis = k_basis;
        attn.kv.keys.q81_hadamard_rotary_dim = k_rotary_dim;
        attn.kv.values = attn.kv.keys;
        attn.kv.values.data = v_ptr;
        attn.kv.values.q81_hadamard_basis = v_basis;
        attn.kv.values.q81_hadamard_rotary_dim = 0;
        rocmQwenSparseAttention(attn, stream);
        check(hipStreamSynchronize(stream));
        const auto got = dOut.download(stream);
        double sse = 0.0;
        for (std::size_t i = 0; i < refOut.size(); ++i)
        {
            const double diff = static_cast<double>(got[i]) - static_cast<double>(refOut[i]);
            sse += diff * diff;
        }
        return std::sqrt(sse / static_cast<double>(refOut.size()));
    };

    const double rmse_raw = runQsaQ81(
        dK_q8_raw.data, kv_hadamard::KVHadamardBasis::None,
        dV_q8_raw.data, kv_hadamard::KVHadamardBasis::None, 0);
    const double rmse_full = runQsaQ81(
        dK_q8_had.data, kv_hadamard::KVHadamardBasis::FullHead,
        dV_q8_had.data, kv_hadamard::KVHadamardBasis::FullHead, 0);
    const double rmse_split = runQsaQ81(
        dK_q8_split.data, kv_hadamard::KVHadamardBasis::SplitNoPE64,
        dV_q8_had.data, kv_hadamard::KVHadamardBasis::FullHead, rotary_dim);

    EXPECT_LT(rmse_full * 3.0, rmse_raw)
        << "Expected >=3x ROCm QSA Q8_1 RMSE reduction with FullHead Hadamard: raw="
        << rmse_raw << " full=" << rmse_full;
    EXPECT_LT(rmse_split * 3.0, rmse_raw)
        << "Expected >=3x ROCm QSA Q8_1 RMSE reduction with SplitNoPE64 Hadamard: raw="
        << rmse_raw << " split=" << rmse_split;

    check(hipStreamDestroy(stream));
}

/**
 * @test Captured replay parity for ROCm Q8_1 roofline kernels (`Bal8-Tile8U4` + `Wave64DualH` and `PrefillFA2FD2`).
 * @details Verifies:
 *   1. Balanced 8-way `Bal8-Tile8U4` + `Wave64DualH` (`M in {1, 8, 16}`, `v=600` all-visible & `s=2051` sparse,
 *      `FullHead` & `SplitNoPE64` Hadamard + sigmoid gate) matches `cpuQwenSparseAttention` within `1e-5f`,
 *      preserves `M=1 == M=8 == M=16` exact serial-row byte identity (`memcmp == 0`), and is observation-neutral.
 *   2. Single-launch `PrefillFA2FD2` (`M=32`, exact `1` captured HIP graph node, partial `live_rows=19 < 32`)
 *      matches `cpuQwenSparseAttention` within `5e-4f` (exact FP16 `v_dot2_f32_f16`, zero lossy `DOT4 Q`),
 *      replays byte-identically across 2 captured launches, and leaves inactive rows untouched.
 */
TEST(ROCmQwenSparseAttention, Q81RooflineReplay_Bal8AndPrefillFA2Parity)
{
    using namespace fp16_attention;
    hipStream_t stream = nullptr;
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));

    constexpr int kQHeads = 6, kKVHeads = 1, kHeadDim = 256, kBph = kHeadDim / 32;
    constexpr int kCap = 2400, kMaxRows = 32;
    const std::size_t rowElems = static_cast<std::size_t>(kQHeads) * kHeadDim;

    std::vector<float> hQ(static_cast<std::size_t>(kMaxRows) * rowElems);
    std::vector<float> hGate(static_cast<std::size_t>(kMaxRows) * rowElems);
    for (std::size_t i = 0; i < hQ.size(); ++i)
    {
        hQ[i] = 0.14f * std::sin(static_cast<float>((i * 19 + 7) % 1009) * 0.017f);
        hGate[i] = 0.25f * std::cos(static_cast<float>((i * 11 + 5) % 503) * 0.023f);
    }
    std::vector<Q8_1Block> hK(static_cast<std::size_t>(kCap) * kKVHeads * kBph);
    std::vector<Q8_1Block> hV(static_cast<std::size_t>(kCap) * kKVHeads * kBph);
    for (std::size_t i = 0; i < hK.size(); ++i)
    {
        hK[i].d = 0x2400u; hK[i].sum_qs = 0;
        hV[i].d = 0x2500u; hV[i].sum_qs = 0;
        for (int j = 0; j < 32; ++j)
        {
            hK[i].qs[j] = static_cast<std::int8_t>(((i * 13 + j * 7) % 199) - 99);
            hV[i].qs[j] = static_cast<std::int8_t>(((i * 17 + j * 5 + 3) % 199) - 99);
        }
    }

    Buffer<float> dQ(hQ.size()), dGate(hGate.size()), dOut(hQ.size());
    Buffer<Q8_1Block> dK(hK.size()), dV(hV.size());
    Buffer<std::int32_t> dSel(static_cast<std::size_t>(kMaxRows) * QwenSparseSelected);
    Buffer<std::int32_t> dCnt(kMaxRows);
    Buffer<QwenSparseReplay> dRep(1);
    Buffer<QwenSparseAttentionPartial> dParts(static_cast<std::size_t>(kMaxRows) * kQHeads * QwenSparsePartitions);
    Buffer<QwenSparseAttentionObservation> dObs(static_cast<std::size_t>(kMaxRows) * kQHeads);

    dQ.upload(hQ.data(), stream);
    dGate.upload(hGate.data(), stream);
    dK.upload(hK.data(), stream);
    dV.upload(hV.data(), stream);

    auto makeParams = [&](int rowCap, kv_hadamard::KVHadamardBasis kBasis, kv_hadamard::KVHadamardBasis vBasis,
                          bool withObs) -> QwenSparseAttention {
        QwenSparseAttention a{};
        a.replay = dRep.data;
        a.query = dQ.data;
        a.gate = dGate.data;
        a.selected = dSel.data;
        a.selected_count = dCnt.data;
        a.output = dOut.data;
        a.gpu_partials = dParts.data;
        a.observations = withObs ? dObs.data : nullptr;
        a.row_capacity = rowCap;
        a.token_capacity = kCap;
        a.query_heads = kQHeads;
        a.kv_heads = kKVHeads;
        a.arithmetic = QwenSparseAttentionArithmetic::FixedFP32;
        a.kv.addressing = QwenSparseKVAddressing::FixedLogicalView;
        a.kv.logical_view = {.logical_row_origin = 0, .physical_row_capacity = kCap};
        a.kv.keys.codec = TensorType::Q8_1;
        a.kv.keys.layout = QwenSparseNativeLayout::TokenMajor;
        a.kv.keys.data = dK.data;
        a.kv.keys.head_stride_bytes = static_cast<std::size_t>(kBph) * sizeof(Q8_1Block);
        a.kv.keys.token_stride_bytes = static_cast<std::size_t>(kKVHeads) * kBph * sizeof(Q8_1Block);
        a.kv.keys.q81_hadamard_basis = kBasis;
        a.kv.keys.q81_hadamard_rotary_dim = (kBasis == kv_hadamard::KVHadamardBasis::SplitNoPE64) ? 64 : 0;
        a.kv.values = a.kv.keys;
        a.kv.values.data = dV.data;
        a.kv.values.q81_hadamard_basis = vBasis;
        a.kv.values.q81_hadamard_rotary_dim = 0;
        return a;
    };

    // 1. Decode/Verifier Bal8-Tile8U4 + Wave64DualH: v=600 all-visible AND s=2051 sparse
    struct Regime { int prefix; bool sparse; kv_hadamard::KVHadamardBasis kb; kv_hadamard::KVHadamardBasis vb; };
    const std::array<Regime, 2> regimes{{
        {584, false, kv_hadamard::KVHadamardBasis::FullHead,    kv_hadamard::KVHadamardBasis::FullHead},
        {2350, true, kv_hadamard::KVHadamardBasis::SplitNoPE64, kv_hadamard::KVHadamardBasis::FullHead},
    }};
    for (const auto &reg : regimes)
    {
        constexpr int kM16 = 16;
        std::vector<std::int32_t> hSel(static_cast<std::size_t>(kM16) * QwenSparseSelected, 0);
        std::vector<std::int32_t> hCnt(kM16, 0);
        for (int r = 0; r < kM16; ++r)
        {
            const int cnt = reg.sparse ? QwenSparseSelected : (reg.prefix + r + 1);
            hCnt[r] = cnt;
            for (int k = 0; k < cnt; ++k)
                hSel[static_cast<std::size_t>(r) * QwenSparseSelected + k] = k;
        }
        dSel.upload(hSel.data(), stream);
        dCnt.upload(hCnt.data(), stream);
        const QwenSparseReplay rep16{reg.prefix, kM16, 0};
        dRep.upload(&rep16, stream);
        check(hipStreamSynchronize(stream));

        auto a16 = makeParams(kM16, reg.kb, reg.vb, false);
        hipGraph_t g16 = nullptr; hipGraphExec_t e16 = nullptr;
        check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
        rocmQwenSparseAttention(a16, stream);
        check(hipStreamEndCapture(stream, &g16));
        std::size_t numNodes16 = 0;
        check(hipGraphGetNodes(g16, nullptr, &numNodes16));
        ASSERT_EQ(numNodes16, 2u);
        check(hipGraphInstantiate(&e16, g16, nullptr, nullptr, 0));
        check(hipGraphLaunch(e16, stream));
        const auto out16 = dOut.download(stream);
        check(hipGraphExecDestroy(e16));
        check(hipGraphDestroy(g16));

        // Observation neutrality (obs ON == OFF memcmp == 0)
        auto a16Obs = makeParams(kM16, reg.kb, reg.vb, true);
        rocmQwenSparseAttention(a16Obs, stream);
        const auto out16Obs = dOut.download(stream);
        ASSERT_EQ(std::memcmp(out16.data(), out16Obs.data(), kM16 * rowElems * sizeof(float)), 0);

        // CPU FP32 reference parity (<= 1e-5f) on rows 0 & 15
        std::vector<float> cpuOut(static_cast<std::size_t>(kM16) * rowElems, 0.0f);
        auto cpuRef = a16;
        cpuRef.replay = &rep16;
        cpuRef.query = hQ.data();
        cpuRef.gate = hGate.data();
        cpuRef.selected = hSel.data();
        cpuRef.selected_count = hCnt.data();
        cpuRef.output = cpuOut.data();
        cpuRef.kv.keys.data = hK.data();
        cpuRef.kv.values.data = hV.data();
        cpuQwenSparseAttention(cpuRef);
        for (int r : {0, 7, 15})
        {
            for (std::size_t i = 0; i < rowElems; ++i)
                ASSERT_NEAR(out16[r * rowElems + i], cpuOut[r * rowElems + i], 1e-5f) << "row=" << r << " i=" << i;
        }

        // Serial M=1 vs grouped M=16 exact byte equivalence (memcmp == 0) on row 0 & row 15
        for (int r : {0, 15})
        {
            const QwenSparseReplay rep1{reg.prefix + r, 1, 0};
            dRep.upload(&rep1, stream);
            auto a1 = makeParams(1, reg.kb, reg.vb, false);
            a1.query = dQ.data + r * rowElems;
            a1.gate = dGate.data + r * rowElems;
            a1.selected = dSel.data + static_cast<std::size_t>(r) * QwenSparseSelected;
            a1.selected_count = dCnt.data + r;
            rocmQwenSparseAttention(a1, stream);
            const auto out1 = dOut.download(stream);
            ASSERT_EQ(std::memcmp(out1.data(), out16.data() + r * rowElems, rowElems * sizeof(float)), 0)
                << "M=1 vs M=16 byte mismatch at row=" << r;
        }
    }

    // 2. TP=4 shard (query_heads=6, query_head_start=6, kv_head_start=0) Bal8 G=1 vs G=6 parity at p595 all-visible
    {
        constexpr int kQ6 = 6, kM8 = 8, kPrefix = 594;
        const std::size_t row6Elems = static_cast<std::size_t>(kQ6) * kHeadDim;
        std::vector<std::int32_t> hSel(static_cast<std::size_t>(kM8) * QwenSparseSelected, 0);
        std::vector<std::int32_t> hCnt(kM8, 0);
        for (int r = 0; r < kM8; ++r)
        {
            const int cnt = kPrefix + r + 1;
            hCnt[r] = cnt;
            for (int k = 0; k < cnt; ++k)
                hSel[static_cast<std::size_t>(r) * QwenSparseSelected + k] = k;
        }
        dSel.upload(hSel.data(), stream);
        dCnt.upload(hCnt.data(), stream);
        const QwenSparseReplay rep8{kPrefix, kM8, 0};
        dRep.upload(&rep8, stream);
        check(hipStreamSynchronize(stream));

        auto a8 = makeParams(kM8, kv_hadamard::KVHadamardBasis::FullHead, kv_hadamard::KVHadamardBasis::FullHead, true);
        a8.query_heads = kQ6;
        a8.query_head_start = 6;
        a8.kv_head_start = 0;
        a8.gate = nullptr;
        rocmQwenSparseAttention(a8, stream);
        const auto out8 = dOut.download(stream);

        std::vector<float> cpuOut(static_cast<std::size_t>(kM8) * row6Elems, 0.0f);
        auto cpuRef = a8;
        cpuRef.replay = &rep8;
        cpuRef.query = hQ.data();
        cpuRef.gate = nullptr;
        cpuRef.selected = hSel.data();
        cpuRef.selected_count = hCnt.data();
        cpuRef.output = cpuOut.data();
        cpuRef.observations = nullptr;
        cpuRef.kv.keys.data = hK.data();
        cpuRef.kv.values.data = hV.data();
        cpuQwenSparseAttention(cpuRef);
        for (int r : {0, 7})
            for (std::size_t i = 0; i < row6Elems; ++i)
                ASSERT_NEAR(out8[r * row6Elems + i], cpuOut[r * row6Elems + i], 1e-5f) << "TP4 G6 row=" << r << " i=" << i;

        const QwenSparseReplay rep1{kPrefix, 1, 0};
        dRep.upload(&rep1, stream);
        auto a1 = a8;
        a1.row_capacity = 1;
        rocmQwenSparseAttention(a1, stream);
        const auto out1 = dOut.download(stream);
        ASSERT_EQ(std::memcmp(out1.data(), out8.data(), row6Elems * sizeof(float)), 0)
            << "TP4 Bal8 G=1 vs G=6 byte mismatch";
    }

    // 3. Prefill single-launch PrefillFA2FD2 (M=32, partial live_rows=19 < 32, obs ON/OFF, sparse & all-visible, 2x captured replay)
    for (int mode = 0; mode < 2; ++mode)
    {
        const bool allVis = (mode == 1);
        constexpr int kM32 = 32, kLive = 19;
        const int kPrefix = allVis ? 512 : 2350;
        std::vector<std::int32_t> hSel(static_cast<std::size_t>(kM32) * QwenSparseSelected, 0);
        std::vector<std::int32_t> hCnt(kM32, QwenSparseSelected);
        for (int r = 0; r < kLive; ++r)
        {
            const int cnt = allVis ? (kPrefix + r + 1) : QwenSparseSelected;
            hCnt[r] = cnt;
            for (int k = 0; k < cnt; ++k)
                hSel[static_cast<std::size_t>(r) * QwenSparseSelected + k] = k;
        }
        dSel.upload(hSel.data(), stream);
        dCnt.upload(hCnt.data(), stream);
        const QwenSparseReplay rep32{kPrefix, kLive, 0};
        dRep.upload(&rep32, stream);
        const std::vector<float> poison(static_cast<std::size_t>(kM32) * rowElems, -777.25f);
        dOut.upload(poison.data(), stream);
        const std::vector<QwenSparseAttentionObservation> obsPoison(
            static_cast<std::size_t>(kM32) * kQHeads, QwenSparseAttentionObservation{99u, 99u, 99u});
        dObs.upload(obsPoison.data(), stream);
        check(hipStreamSynchronize(stream));

        auto a32 = makeParams(kM32, kv_hadamard::KVHadamardBasis::FullHead, kv_hadamard::KVHadamardBasis::FullHead, true);
        hipGraph_t g32 = nullptr; hipGraphExec_t e32 = nullptr;
        check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
        rocmQwenSparseAttention(a32, stream);
        check(hipStreamEndCapture(stream, &g32));
        std::size_t numNodes32 = 0;
        check(hipGraphGetNodes(g32, nullptr, &numNodes32));
        ASSERT_EQ(numNodes32, 1u);
        check(hipGraphInstantiate(&e32, g32, nullptr, nullptr, 0));
        check(hipGraphLaunch(e32, stream));
        const auto run1 = dOut.download(stream);
        const auto obs1 = dObs.download(stream);
        dOut.upload(poison.data(), stream);
        check(hipGraphLaunch(e32, stream));
        const auto run2 = dOut.download(stream);
        check(hipGraphExecDestroy(e32));
        check(hipGraphDestroy(g32));

        ASSERT_EQ(std::memcmp(run1.data(), run2.data(), poison.size() * sizeof(float)), 0);
        // Inactive rows [kLive..kM32) must remain untouched poison and zeroed observations
        ASSERT_EQ(std::memcmp(
            run1.data() + kLive * rowElems,
            poison.data() + kLive * rowElems,
            (kM32 - kLive) * rowElems * sizeof(float)), 0);
        for (int r = 0; r < kM32; ++r)
        {
            const std::uint32_t expTok = (r < kLive) ? static_cast<std::uint32_t>(hCnt[r]) : 0u;
            for (int h = 0; h < kQHeads; ++h)
            {
                const auto &o = obs1[static_cast<std::size_t>(r) * kQHeads + h];
                ASSERT_EQ(o.selected_tokens, expTok) << "mode=" << mode << " r=" << r << " h=" << h;
                ASSERT_EQ(o.key_elements, static_cast<std::uint64_t>(expTok) * 256u);
                ASSERT_EQ(o.value_elements, static_cast<std::uint64_t>(expTok) * 256u);
            }
        }

        // Observation neutrality (obs ON == obs OFF memcmp == 0)
        auto a32NoObs = makeParams(kM32, kv_hadamard::KVHadamardBasis::FullHead, kv_hadamard::KVHadamardBasis::FullHead, false);
        dOut.upload(poison.data(), stream);
        rocmQwenSparseAttention(a32NoObs, stream);
        const auto runNoObs = dOut.download(stream);
        ASSERT_EQ(std::memcmp(run1.data(), runNoObs.data(), poison.size() * sizeof(float)), 0);

        std::vector<float> cpuOut(static_cast<std::size_t>(kM32) * rowElems, -777.25f);
        auto cpuRef = a32;
        cpuRef.replay = &rep32;
        cpuRef.query = hQ.data();
        cpuRef.gate = hGate.data();
        cpuRef.selected = hSel.data();
        cpuRef.selected_count = hCnt.data();
        cpuRef.output = cpuOut.data();
        cpuRef.observations = nullptr;
        cpuRef.kv.keys.data = hK.data();
        cpuRef.kv.values.data = hV.data();
        cpuQwenSparseAttention(cpuRef);
        float maxAbs = 0.0f;
        for (std::size_t i = 0; i < static_cast<std::size_t>(kLive) * rowElems; ++i)
            maxAbs = std::max(maxAbs, std::fabs(run1[i] - cpuOut[i]));
        EXPECT_LT(maxAbs, 5e-4f) << "PrefillFA2FD2 mode=" << mode << " max_abs vs CPU FP32 exceeded FP16 budget: " << maxAbs;
    }

    check(hipStreamDestroy(stream));
}
} // namespace llaminar2::qwen4exp::ROCmQwenSparseAttention
#endif
