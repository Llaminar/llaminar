/**
 * @file Test__CPUNativeQuantisedAMXParity.cpp
 * @brief 0-ULP bit-exact parity and runtime-toggle verification for Intel AMX-INT8 codebook panels.
 *
 * Verifies:
 * 1. `LLAMINAR_CPU_AMX=0|1` disables and re-enables AMX dispatch cleanly via `DebugEnv::reload()`.
 * 2. All 23 NativeQuantised codebooks match the serial M=1 / AVX-512 oracle with 0-ULP bitwise
 *    equality under BOTH `BackendNative` and `GPUAlignedExpert`, across full (`N=64`) and tail
 *    (`N=37`) chunks, single (`k_tiles=1`) and ordered multi-partition (`k_tiles=3`) K schedules,
 *    and strip heights covering partial (`M=6`), full (`M=16`), and multi-tile (`M=20`) AMX strips.
 * 3. All 5 AMX entrypoints (`runCodebookStripChunkPanelAMX`, `runCodebookStripChunkKRangePanelAMX`,
 *    `runCodebookContiguousBandPanelAMX` with bias, `runCodebookTwoTermChunkPanelAMX`, and
 *    `dotQ4ShadowTile16BatchAMX`) produce 0-ULP bit-exact outputs.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "kernels/cpu/gemm/CPUNativeQuantisedCodebookPanelsAMX.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedGemmKernel.h"
#include "tensors/FP16Utils.h"
#include "tensors/SIMDHelpers.h"
#include "tensors/Tensors.h"
#include "utils/CPUProjectionTestWorkspace.h"
#include "utils/DebugEnv.h"
#include "utils/QuantizedVerifierFormats.h"

namespace llaminar2::cpu::native_quantised::codebook_panels_amx
{
    namespace
    {
        bool multiplyViaTensor(
            ITensorGemm &kernel,
            const float *A_data,
            float *C_data,
            int M,
            int N,
            int K)
        {
            FP32Tensor A_tensor(std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(K)});
            std::memcpy(A_tensor.mutable_data(), A_data, static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(float));
            FP32Tensor C_tensor(std::vector<size_t>{static_cast<size_t>(M), static_cast<size_t>(N)});
            ::llaminar2::test::CPUProjectionTestWorkspace workspace(
                M, K, ::llaminar2::test::cpuProjectionTestRequirements(M, {&kernel}));
            const bool ok = kernel.multiply_tensor(
                &A_tensor, &C_tensor, M, N, K, true, 1.0f, 0.0f, nullptr, nullptr, -1, workspace.get());
            if (ok)
                std::memcpy(C_data, C_tensor.data(), static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float));
            return ok;
        }

        class ScopedAMXEnv final
        {
        public:
            explicit ScopedAMXEnv(const char *value)
            {
                if (const char *prev = std::getenv("LLAMINAR_CPU_AMX"))
                {
                    had_prev_ = true;
                    prev_value_ = prev;
                }
                if (value)
                    setenv("LLAMINAR_CPU_AMX", value, 1);
                else
                    unsetenv("LLAMINAR_CPU_AMX");
                ::llaminar2::mutableDebugEnv().reload();
            }

            ~ScopedAMXEnv()
            {
                if (had_prev_)
                    setenv("LLAMINAR_CPU_AMX", prev_value_.c_str(), 1);
                else
                    unsetenv("LLAMINAR_CPU_AMX");
                ::llaminar2::mutableDebugEnv().reload();
            }

            ScopedAMXEnv(const ScopedAMXEnv &) = delete;
            ScopedAMXEnv &operator=(const ScopedAMXEnv &) = delete;

        private:
            bool had_prev_ = false;
            std::string prev_value_;
        };

        void expectBitwiseEqual(
            const std::string &label,
            const float *actual,
            const float *expected,
            size_t count)
        {
            for (size_t i = 0; i < count; ++i)
            {
                const uint32_t a_bits = std::bit_cast<uint32_t>(actual[i]);
                const uint32_t e_bits = std::bit_cast<uint32_t>(expected[i]);
                ASSERT_EQ(a_bits, e_bits)
                    << label << " mismatch at idx=" << i
                    << " actual=" << actual[i] << " expected=" << expected[i];
            }
        }

        std::vector<float> makeDeterministicInputs(size_t count, uint32_t seed)
        {
            std::mt19937 rng(seed);
            std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
            std::vector<float> out(count);
            for (float &v : out)
                v = dist(rng);
            return out;
        }

        std::vector<Q8_1Block> quantizeRowsQ8(const std::vector<float> &fp, int M, int K)
        {
            const int kb = K / 32;
            std::vector<Q8_1Block> q8(static_cast<size_t>(M) * static_cast<size_t>(kb));
            for (int r = 0; r < M; ++r)
            {
                for (int b = 0; b < kb; ++b)
                {
                    simd::quantize_single_block(
                        fp.data() + static_cast<size_t>(r) * static_cast<size_t>(K) + static_cast<size_t>(b) * 32u,
                        q8[static_cast<size_t>(r) * static_cast<size_t>(kb) + static_cast<size_t>(b)]);
                }
            }
            return q8;
        }

        TEST(CPUNativeQuantisedAMXParityTest, RuntimeEnvToggleControlsAMXDispatch)
        {
            CPUNativeQuantisedPackedWeights w{};
            w.encoding = CPUNativeQuantisedEncoding::Q4KSuperblockCoded;
            w.codebook_id = 5;

            {
                ScopedAMXEnv off("0");
                EXPECT_FALSE(cpuAMXEnabled());
                EXPECT_FALSE(canUseAMXInt8(ISALevel::AVX512));
                EXPECT_FALSE(canUseCodebookPanelAMX(w, ISALevel::AVX512));
            }
            {
                ScopedAMXEnv on("1");
                EXPECT_TRUE(cpuAMXEnabled());
                EXPECT_FALSE(canUseAMXInt8(ISALevel::AVX2));
                EXPECT_FALSE(canUseCodebookPanelAMX(w, ISALevel::AVX2));
#if LLAMINAR_COMPILED_WITH_AMX
                const bool hw_ready = cpu_amx_int8_ready();
                EXPECT_EQ(canUseAMXInt8(ISALevel::AVX512), hw_ready);
                EXPECT_EQ(canUseCodebookPanelAMX(w, ISALevel::AVX512), hw_ready);
#else
                EXPECT_FALSE(canUseAMXInt8(ISALevel::AVX512));
                EXPECT_FALSE(canUseCodebookPanelAMX(w, ISALevel::AVX512));
#endif
            }
        }

        TEST(CPUNativeQuantisedAMXParityTest, All23CodebooksAreZeroULPBitExactAcrossPoliciesAndEntrypoints)
        {
            if (!canUseAMXInt8(activeISALevel()))
                GTEST_SKIP() << "Host or build does not have active Intel AMX-INT8";

            constexpr int K = 512;
            constexpr int kBlocks = K / 32;
            constexpr int kRowCases[] = {6, 10, 16, 19, 37};
            constexpr int kNValues[] = {64, 37};
            constexpr CPUProjectionNumericalPolicy kPolicies[] = {
                CPUProjectionNumericalPolicy::BackendNative,
                CPUProjectionNumericalPolicy::GPUAlignedExpert,
            };

            const auto primary_fp = makeDeterministicInputs(37u * K, 1337u);
            const auto residual_fp = makeDeterministicInputs(37u * K, 7331u);
            const auto bias = makeDeterministicInputs(64u, 9001u);
            const auto primary_q8 = quantizeRowsQ8(primary_fp, 37, K);
            const auto residual_q8 = quantizeRowsQ8(residual_fp, 37, K);

            const auto &formats = llaminar2::test::quantizedVerifierFormats();
            ASSERT_GE(formats.size(), 21u);

            for (const auto &fmt : formats)
            {
                SCOPED_TRACE(fmt.label);
                for (int N : kNValues)
                {
                    auto weights = fmt.create({static_cast<size_t>(N), static_cast<size_t>(K)}, 42u + static_cast<uint32_t>(N));
                    ASSERT_NE(weights, nullptr) << fmt.label;

                    for (const auto policy : kPolicies)
                    {
                        const std::string tag = std::string(fmt.label) + " N=" + std::to_string(N) +
                            " policy=" + (policy == CPUProjectionNumericalPolicy::GPUAlignedExpert ? "GPUAligned" : "BackendNative");

                        CPUNativeQuantisedGemmKernel kernel(weights.get(), 0, -1, policy);
                        ASSERT_TRUE(kernel.isValid()) << tag;
                        const auto &packed = kernel.packedWeights();
                        ASSERT_TRUE(canUseCodebookPanelAMX(packed, activeISALevel())) << tag;

                        // 1. End-to-end multiply_tensor(): AMX=1 vs AMX=0 (0-ULP bitwise identity)
                        for (int M : kRowCases)
                        {
                            std::vector<float> out_ref(static_cast<size_t>(M) * static_cast<size_t>(N), 0.0f);
                            std::vector<float> out_amx(static_cast<size_t>(M) * static_cast<size_t>(N), 0.0f);
                            {
                                ScopedAMXEnv off("0");
                                ASSERT_TRUE(multiplyViaTensor(kernel, primary_fp.data(), out_ref.data(), M, N, K)) << tag;
                            }
                            {
                                ScopedAMXEnv on("1");
                                ASSERT_TRUE(multiplyViaTensor(kernel, primary_fp.data(), out_amx.data(), M, N, K)) << tag;
                            }
                            expectBitwiseEqual(tag + " multiply M=" + std::to_string(M),
                                               out_amx.data(), out_ref.data(), out_ref.size());
                        }

                        // 2. Direct panel entrypoints (StripChunk, KRange, ContiguousBand+Bias, TwoTermQ8)
                        constexpr int M = 26;
                        std::vector<const Q8_1Block *> pri_ptrs(M);
                        std::vector<const Q8_1Block *> res_ptrs(M);
                        for (int r = 0; r < M; ++r)
                        {
                            pri_ptrs[r] = primary_q8.data() + static_cast<size_t>(r) * kBlocks;
                            res_ptrs[r] = residual_q8.data() + static_cast<size_t>(r) * kBlocks;
                        }

                        alignas(64) float strip_t1[M][kPanelChunkColsAMX]{};
                        alignas(64) float krange_t1[M][kPanelChunkColsAMX]{};
                        ASSERT_TRUE(runCodebookStripChunkPanelAMX(
                            packed, pri_ptrs.data(), M, strip_t1, 0, kBlocks, 1, kBlocks, nullptr, nullptr, N)) << tag;
                        ASSERT_TRUE(runCodebookStripChunkKRangePanelAMX(
                            packed, pri_ptrs.data(), M, krange_t1, 0, 0, kBlocks, N)) << tag;
                        for (int r = 0; r < M; ++r)
                            expectBitwiseEqual(tag + " StripChunk==KRange r=" + std::to_string(r),
                                               krange_t1[r], strip_t1[r], static_cast<size_t>(N));

                        // Ordered multi-partition k_tiles=3 (bpt=6 -> partitions [0..6), [6..12), [12..16))
                        alignas(64) float strip_t3[M][kPanelChunkColsAMX]{};
                        std::vector<float> band_t3(static_cast<size_t>(M) * 64u, 0.0f);
                        ASSERT_TRUE(runCodebookStripChunkPanelAMX(
                            packed, pri_ptrs.data(), M, strip_t3, 0, kBlocks, 3, 6, nullptr, nullptr, N)) << tag;
                        ASSERT_TRUE(runCodebookContiguousBandPanelAMX(
                            packed, primary_q8.data(), nullptr, nullptr, M, kBlocks,
                            band_t3.data(), 64u, bias.data(), 0, 3, 6, N, false)) << tag;
                        for (int r = 0; r < M; ++r)
                        {
                            std::vector<float> expected_biased(static_cast<size_t>(N));
                            for (int c = 0; c < N; ++c)
                                expected_biased[static_cast<size_t>(c)] = strip_t3[r][c] + bias[static_cast<size_t>(c)];
                            expectBitwiseEqual(tag + " ContiguousBand+Bias k_tiles=3 r=" + std::to_string(r),
                                               band_t3.data() + static_cast<size_t>(r) * 64u,
                                               expected_biased.data(), static_cast<size_t>(N));
                        }

                        // Fused TwoTermQ8 (primary + residual) across live_rows=9 (18 interleaved Q8 rows)
                        constexpr int kLive = 9;
                        alignas(64) float res_t1[kLive][kPanelChunkColsAMX]{};
                        ASSERT_TRUE(runCodebookStripChunkPanelAMX(
                            packed, res_ptrs.data(), kLive, res_t1, 0, kBlocks, 1, kBlocks, nullptr, nullptr, N)) << tag;
                        std::vector<float> two_term(static_cast<size_t>(kLive) * 64u, 0.0f);
                        ASSERT_TRUE(runCodebookTwoTermChunkPanelAMX(
                            packed, primary_q8.data(), residual_q8.data(), two_term.data(), 64u,
                            kLive, 0, N, nullptr, nullptr, false)) << tag;
                        for (int r = 0; r < kLive; ++r)
                        {
                            std::vector<float> expected_sum(static_cast<size_t>(N));
                            for (int c = 0; c < N; ++c)
                                expected_sum[static_cast<size_t>(c)] = strip_t1[r][c] + res_t1[r][c];
                            expectBitwiseEqual(tag + " TwoTermQ8 r=" + std::to_string(r),
                                               two_term.data() + static_cast<size_t>(r) * 64u,
                                               expected_sum.data(), static_cast<size_t>(N));
                        }
                    }
                }
            }

            // 3. Large-K (> 16 blocks) Q8_Direct fused TwoTermQ8 AMX parity (z-outer path, full & tail N)
            const auto *q8_fmt = [&]() -> decltype(&formats[0]) {
                for (const auto &f : formats)
                    if (std::string(f.label) == "Q8_0")
                        return &f;
                return nullptr;
            }();
            ASSERT_NE(q8_fmt, nullptr);
            constexpr int kLargeK = 1024;
            constexpr int kLargeBlocks = kLargeK / 32; // 32 > 16 -> exercises large-K z-outer branch
            constexpr int kLargeLive = 11;             // 22 interleaved rows -> 1 full tile + 1 partial (pr=3 -> FixedM=8)
            const auto lp_fp = makeDeterministicInputs(static_cast<size_t>(kLargeLive) * kLargeK, 4242u);
            const auto lr_fp = makeDeterministicInputs(static_cast<size_t>(kLargeLive) * kLargeK, 2424u);
            const auto lp_q8 = quantizeRowsQ8(lp_fp, kLargeLive, kLargeK);
            const auto lr_q8 = quantizeRowsQ8(lr_fp, kLargeLive, kLargeK);
            std::vector<const Q8_1Block *> lp_ptrs(kLargeLive), lr_ptrs(kLargeLive);
            for (int r = 0; r < kLargeLive; ++r)
            {
                lp_ptrs[r] = lp_q8.data() + static_cast<size_t>(r) * kLargeBlocks;
                lr_ptrs[r] = lr_q8.data() + static_cast<size_t>(r) * kLargeBlocks;
            }
            for (int N : kNValues)
            {
                auto w = q8_fmt->create({static_cast<size_t>(N), static_cast<size_t>(kLargeK)}, 88u + static_cast<uint32_t>(N));
                ASSERT_NE(w, nullptr);
                for (const auto policy : kPolicies)
                {
                    CPUNativeQuantisedGemmKernel kernel(w.get(), 0, -1, policy);
                    const auto &packed = kernel.packedWeights();
                    alignas(64) float p_out[kLargeLive][kPanelChunkColsAMX]{};
                    alignas(64) float r_out[kLargeLive][kPanelChunkColsAMX]{};
                    ASSERT_TRUE(runCodebookStripChunkPanelAMX(
                        packed, lp_ptrs.data(), kLargeLive, p_out, 0, kLargeBlocks, 1, kLargeBlocks, nullptr, nullptr, N));
                    ASSERT_TRUE(runCodebookStripChunkPanelAMX(
                        packed, lr_ptrs.data(), kLargeLive, r_out, 0, kLargeBlocks, 1, kLargeBlocks, nullptr, nullptr, N));
                    std::vector<float> tt_out(static_cast<size_t>(kLargeLive) * 64u, 0.0f);
                    ASSERT_TRUE(runCodebookTwoTermChunkPanelAMX(
                        packed, lp_q8.data(), lr_q8.data(), tt_out.data(), 64u,
                        kLargeLive, 0, N, nullptr, nullptr, false));
                    for (int r = 0; r < kLargeLive; ++r)
                    {
                        std::vector<float> exp(static_cast<size_t>(N));
                        for (int c = 0; c < N; ++c)
                            exp[static_cast<size_t>(c)] = p_out[r][c] + r_out[r][c];
                        expectBitwiseEqual("LargeK Q8_Direct TwoTermQ8 N=" + std::to_string(N) + " r=" + std::to_string(r),
                                           tt_out.data() + static_cast<size_t>(r) * 64u, exp.data(), static_cast<size_t>(N));
                    }
                }
            }
        }

        TEST(CPUNativeQuantisedAMXParityTest, DotQ4ShadowTile16BatchAMXMatchesScalarFMAOracleBitwise)
        {
            if (!canUseAMXInt8(activeISALevel()))
                GTEST_SKIP() << "Host or build does not have active Intel AMX-INT8";

            constexpr int kTiles = 4;
            constexpr int kBpr = 5; // Tests both paired loop (2 pairs) and odd-block tail (+1).
            constexpr int kRows = 13;
            constexpr size_t kPairBytes = 576u; // 2*256 nibbles + 2*32 fp16 scales
            constexpr size_t kTailBytes = 288u; // 256 nibbles + 32 fp16 scales
            constexpr size_t kTileStride = (kBpr / 2) * kPairBytes + (kBpr & 1) * kTailBytes;

            std::mt19937 rng(20261226u);
            std::vector<uint8_t> tiles(static_cast<size_t>(kTiles) * kTileStride);
            for (int t = 0; t < kTiles; ++t)
            {
                uint8_t *base = tiles.data() + static_cast<size_t>(t) * kTileStride;
                uint8_t *p = base;
                for (int kp = 0; kp < kBpr / 2; ++kp, p += kPairBytes)
                {
                    for (size_t i = 0; i < 512u; ++i)
                        p[i] = static_cast<uint8_t>(rng() & 0xFFu);
                    for (int s = 0; s < 32; ++s)
                    {
                        const float v = std::uniform_real_distribution<float>(-0.25f, 0.25f)(rng);
                        const uint16_t h = fp32_to_fp16(v);
                        std::memcpy(p + 512u + static_cast<size_t>(s) * 2u, &h, 2u);
                    }
                }
                if (kBpr & 1)
                {
                    for (size_t i = 0; i < 256u; ++i)
                        p[i] = static_cast<uint8_t>(rng() & 0xFFu);
                    for (int s = 0; s < 16; ++s)
                    {
                        const float v = std::uniform_real_distribution<float>(-0.25f, 0.25f)(rng);
                        const uint16_t h = fp32_to_fp16(v);
                        std::memcpy(p + 256u + static_cast<size_t>(s) * 2u, &h, 2u);
                    }
                }
            }

            std::vector<int8_t> a_amx(static_cast<size_t>(kBpr) * 512u, 0);
            std::vector<float> da_amx(static_cast<size_t>(kBpr) * 16u, 0.0f);
            std::vector<float> neg8_amx(static_cast<size_t>(kBpr) * 16u, 0.0f);
            std::uniform_int_distribution<int> qdist(-127, 127);
            std::uniform_real_distribution<float> sdist(0.001f, 0.1f);
            for (int kb = 0; kb < kBpr; ++kb)
            {
                for (int r = 0; r < kRows; ++r)
                {
                    int sum_qs = 0;
                    for (int k = 0; k < 32; ++k)
                    {
                        const int8_t q = static_cast<int8_t>(qdist(rng));
                        a_amx[static_cast<size_t>(kb) * 512u + static_cast<size_t>(r) * 32u + static_cast<size_t>(k)] = q;
                        sum_qs += q;
                    }
                    const float d = sdist(rng);
                    da_amx[static_cast<size_t>(kb) * 16u + static_cast<size_t>(r)] = d;
                    neg8_amx[static_cast<size_t>(kb) * 16u + static_cast<size_t>(r)] = -8.0f * d * static_cast<float>(sum_qs);
                }
            }

            alignas(64) float amx_out[kTiles][16][16]{};
            dotQ4ShadowTile16BatchAMX(
                tiles.data(), kTileStride, 0, kTiles, tiles.data() + tiles.size(),
                a_amx.data(), da_amx.data(), neg8_amx.data(), kBpr, kRows, amx_out);

            for (int t = 0; t < kTiles; ++t)
            {
                const uint8_t *base = tiles.data() + static_cast<size_t>(t) * kTileStride;
                for (int r = 0; r < kRows; ++r)
                {
                    float oracle[16]{};
                    auto eval_block = [&](const uint8_t *nib_p, const uint8_t *sc_p, int kb) {
                        const float da = da_amx[static_cast<size_t>(kb) * 16u + static_cast<size_t>(r)];
                        const float n8 = neg8_amx[static_cast<size_t>(kb) * 16u + static_cast<size_t>(r)];
                        const int8_t *a_row = a_amx.data() + static_cast<size_t>(kb) * 512u + static_cast<size_t>(r) * 32u;
                        for (int col = 0; col < 16; ++col)
                        {
                            int32_t dot = 0;
                            for (int j4 = 0; j4 < 4; ++j4)
                            {
                                for (int lane = 0; lane < 4; ++lane)
                                {
                                    const uint8_t b = nib_p[static_cast<size_t>(j4) * 64u + static_cast<size_t>(col) * 4u + static_cast<size_t>(lane)];
                                    const int32_t lo = static_cast<int32_t>(b & 0x0Fu);
                                    const int32_t hi = static_cast<int32_t>((b >> 4) & 0x0Fu);
                                    dot += lo * static_cast<int32_t>(a_row[j4 * 4 + lane]);
                                    dot += hi * static_cast<int32_t>(a_row[16 + j4 * 4 + lane]);
                                }
                            }
                            uint16_t h = 0;
                            std::memcpy(&h, sc_p + static_cast<size_t>(col) * 2u, 2u);
                            const float dw = fp16_to_fp32(h);
                            const float inner = std::fma(static_cast<float>(dot), da, n8);
                            oracle[col] = std::fma(dw, inner, oracle[col]);
                        }
                    };
                    const uint8_t *p = base;
                    for (int kp = 0; kp < kBpr / 2; ++kp, p += kPairBytes)
                    {
                        eval_block(p, p + 512u, kp * 2);
                        eval_block(p + 256u, p + 544u, kp * 2 + 1);
                    }
                    if (kBpr & 1)
                        eval_block(p, p + 256u, kBpr - 1);

                    expectBitwiseEqual("dotQ4ShadowTile16BatchAMX t=" + std::to_string(t) + " r=" + std::to_string(r),
                                       amx_out[t][r], oracle, 16u);
                }
            }
        }

        TEST(CPUNativeQuantisedAMXParityTest, QuarterMajorLargeKAndChunkLocalTwoTermAreZeroULPBitExact)
        {
            if (!canUseAMXInt8(activeISALevel()))
                GTEST_SKIP() << "Host or build does not have active Intel AMX-INT8";

            // K = 1536 (48 blocks): forces multi-slice quarter-major (k_quarter_depth=32 -> [0..32) + [32..48))
            // across M=19 (16 + 3 VNNI tail) and M=37 (32 + 5 VNNI tail, M > 24 quarter-major), plus chunk=1
            // TwoTermQ8 with output_is_chunk_local=true (SP-HC Phase 5 contract).
            constexpr int kLargeK = 1536;
            constexpr int kLargeBlocks = kLargeK / 32;
            constexpr int kN = 128; // 2 chunks -> tests chunk=1 with output_is_chunk_local=true
            constexpr int kRowCases[] = {19, 37};
            constexpr CPUProjectionNumericalPolicy kPolicies[] = {
                CPUProjectionNumericalPolicy::BackendNative,
                CPUProjectionNumericalPolicy::GPUAlignedExpert,
            };
            const std::array<std::string, 5> kTargetFormats = {"Q4_K", "Q5_K", "Q5_0", "Q4_0", "Q8_0"};

            const auto primary_fp = makeDeterministicInputs(37u * kLargeK, 15361u);
            const auto residual_fp = makeDeterministicInputs(37u * kLargeK, 15362u);
            const auto primary_q8 = quantizeRowsQ8(primary_fp, 37, kLargeK);
            const auto residual_q8 = quantizeRowsQ8(residual_fp, 37, kLargeK);

            const auto &formats = llaminar2::test::quantizedVerifierFormats();
            int tested = 0;
            for (const auto &fmt : formats)
            {
                if (std::find(kTargetFormats.begin(), kTargetFormats.end(), std::string(fmt.label)) ==
                    kTargetFormats.end())
                {
                    continue;
                }
                ++tested;
                SCOPED_TRACE(fmt.label);
                auto weights = fmt.create({static_cast<size_t>(kN), static_cast<size_t>(kLargeK)}, 5151u);
                ASSERT_NE(weights, nullptr) << fmt.label;

                for (const auto policy : kPolicies)
                {
                    const std::string tag = std::string(fmt.label) + " K=1536 policy=" +
                        (policy == CPUProjectionNumericalPolicy::GPUAlignedExpert ? "GPUAligned" : "BackendNative");
                    CPUNativeQuantisedGemmKernel kernel(weights.get(), 0, -1, policy);
                    ASSERT_TRUE(kernel.isValid()) << tag;
                    const auto &packed = kernel.packedWeights();

                    for (int M : kRowCases)
                    {
                        std::vector<float> out_ref(static_cast<size_t>(M) * static_cast<size_t>(kN), 0.0f);
                        std::vector<float> out_amx(static_cast<size_t>(M) * static_cast<size_t>(kN), 0.0f);
                        {
                            ScopedAMXEnv off("0");
                            ASSERT_TRUE(multiplyViaTensor(kernel, primary_fp.data(), out_ref.data(), M, kN, kLargeK)) << tag;
                        }
                        {
                            ScopedAMXEnv on("1");
                            ASSERT_TRUE(multiplyViaTensor(kernel, primary_fp.data(), out_amx.data(), M, kN, kLargeK)) << tag;
                        }
                        expectBitwiseEqual(tag + " multiply M=" + std::to_string(M),
                                           out_amx.data(), out_ref.data(), out_ref.size());
                    }

                    // Test TwoTermQ8 with output_is_chunk_local=true at chunk=1 across live_rows={1, 10, 11}:
                    // 1 -> single pair-tile, 10 -> 8 + 2 VNNI tail, 11 -> 8 + 3 AMX fractional tile.
                    for (int live_rows : {1, 10, 11})
                    {
                        std::vector<float> full_out(static_cast<size_t>(live_rows) * static_cast<size_t>(kN), -999.0f);
                        std::vector<float> local_out(static_cast<size_t>(live_rows) * 64u, -777.0f);
                        AMXPrepackBuffer pre_buf;
                        const auto pre_view = pre_buf.packTwoTerm(
                            primary_q8.data(), residual_q8.data(), nullptr, nullptr,
                            live_rows, kLargeBlocks,
                            codebookPanelNeedsLowHalfSumAMX(packed), codebookPanelNeedsSumAMX(packed));
                        ASSERT_TRUE(runCodebookTwoTermChunkPanelAMX(
                            packed, primary_q8.data(), residual_q8.data(), full_out.data(),
                            static_cast<size_t>(kN), live_rows, /*chunk=*/1, /*cols_in_chunk=*/64,
                            nullptr, nullptr, false, &pre_view, /*output_is_chunk_local=*/false)) << tag;
                        ASSERT_TRUE(runCodebookTwoTermChunkPanelAMX(
                            packed, primary_q8.data(), residual_q8.data(), local_out.data(),
                            /*output_ldc=*/64u, live_rows, /*chunk=*/1, /*cols_in_chunk=*/64,
                            nullptr, nullptr, false, &pre_view, /*output_is_chunk_local=*/true)) << tag;
                        for (int r = 0; r < live_rows; ++r)
                        {
                            expectBitwiseEqual(
                                tag + " TwoTerm chunk_local live=" + std::to_string(live_rows) + " r=" + std::to_string(r),
                                local_out.data() + static_cast<size_t>(r) * 64u,
                                full_out.data() + static_cast<size_t>(r) * static_cast<size_t>(kN) + 64u,
                                64u);
                        }
                    }
                }
            }
            EXPECT_EQ(tested, static_cast<int>(kTargetFormats.size()));
        }
    } // namespace
} // namespace llaminar2::cpu::native_quantised::codebook_panels_amx
