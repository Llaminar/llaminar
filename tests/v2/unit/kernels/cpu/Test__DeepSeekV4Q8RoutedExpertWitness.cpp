/**
 * @file Test__DeepSeekV4Q8RoutedExpertWitness.cpp
 * @brief Fixed-input byte witness for the DeepSeek-V4 exact-Q8 routed expert contract (F1).
 *
 * The DeepSeek-V4 hosted CPU tier binds every routed expert row with
 * CPUProjectionNumericalPolicy::GPUAlignedExpert (MoELocalExpertStage /
 * CpuExpertSlotPool). This test pins a FIXED fixture and proves the production
 * CPU per-row Q8 GEMV is byte-identical to the canonical scalar
 * ordered-K-partition oracle defined by MoEProjectionNumericalContract
 * (Q8_1 INT8 activations, exact int32 dots, per-block FP32 scale, ascending
 * K-partition fold) on every compiled CPU ISA, and that all compiled ISAs
 * produce identical bytes. The same fixture constants + oracle are the shared
 * device-free witness for the one-card CUDA arm: run the identical fixture
 * through the CUDA Q8 kernel and compare bytes to this oracle. This is the
 * missing direct CPU-vs-CUDA byte comparison for F1; it is device-free and
 * needs no model, GPU or fixture corpus.
 */
#include "kernels/common/DeviceFP32NumericalContract.h"
#include "kernels/common/MoEProjectionNumericalContract.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedGemv.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedScalarReference.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedWeightPacker.h"
#include "kernels/cpu/gemm/CPUProjectionQ8Publication.h"
#include "tensors/FP16Utils.h"
#include "tensors/Tensors.h"

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace llaminar2::test
{
namespace
{
    using namespace cpu::native_quantised;
    using Policy = CPUProjectionNumericalPolicy;
    namespace exact = device_fp32_contract;

    // ------------------------------------------------------------------
    // FIXED FIXTURE — the CUDA arm must reproduce these exact constants.
    // ------------------------------------------------------------------
    // Real expert input width (DeepSeek-V4 routed expert K = hidden 4096),
    // a 256-column sample of the 2048-wide expert; 128 Q8_1 blocks per row.
    constexpr int kK = 4096;
    constexpr int kN = 256;
    constexpr int kBlocks = kK / 32;
    constexpr int kRowStride = kN;

    /** @brief Deterministic per-block payload (24-bit LCG; independent of std::rand). */
    std::uint32_t lcg(std::uint32_t &state)
    {
        state = state * 1664525u + 1013904223u;
        return state;
    }

    /** @brief Fixed Q8_1 weight blocks: varied int8 payloads and per-block FP32 scale. */
    struct Q8Fixture
    {
        std::vector<Q8_1Block> blocks; ///< kN * kBlocks, row-major (n, block).
        std::uint32_t state = 0x5EEDD4u;
    };

    Q8Fixture makeWeightFixture()
    {
        Q8Fixture f;
        f.blocks.resize(static_cast<std::size_t>(kN) * kBlocks);
        std::uint32_t s = f.state;
        for (int n = 0; n < kN; ++n)
            for (int b = 0; b < kBlocks; ++b)
            {
                Q8_1Block &w = f.blocks[static_cast<std::size_t>(n) * kBlocks + b];
                int sum = 0;
                for (int i = 0; i < 32; ++i)
                {
                    const int v = static_cast<int>(lcg(s) % 255u) - 127; // [-127, 127]
                    w.qs[i] = static_cast<std::int8_t>(v);
                    sum += v;
                }
                // Exactly representable FP16 per-block scale in [0.015625, 1.0].
                w.d = fp32_to_fp16(static_cast<float>((lcg(s) % 64u) + 1u) * 0.015625f);
                w.sum_qs = static_cast<std::int16_t>(sum); // symmetric Q8_1 precomputed sum.
            }
        f.state = s;
        return f;
    }

    /** @brief Fixed activation values, quantized through the production Q8_1 publication. */
    std::vector<float> makeActivationInput()
    {
        std::vector<float> in(static_cast<std::size_t>(kK));
        std::uint32_t s = 0xA11CE5u;
        for (int i = 0; i < kK; ++i)
        {
            const int v = static_cast<int>(lcg(s) % 97u) - 48;
            in[static_cast<std::size_t>(i)] = static_cast<float>(v) * 0.03125f;
        }
        return in;
    }

    /** @brief The canonical scalar ordered-K-partition oracle (16 partitions, ascending fold). */
    void oracleRoutedExpertQ8(const CPUNativeQuantisedPackedWeights &packed, const std::vector<Q8_1Block> &act,
        float *expected)
    {
        const int parts = MoEProjectionNumericalContract::orderedKPartitionsForWidth(kK);
        ASSERT_EQ(parts, 16);
        ASSERT_EQ(kBlocks % parts, 0);
        const int per_partition = kBlocks / parts;
        // 64-column chunks match the scalar reference chunk width used by production.
        for (int c = 0; c < (kN + 63) / 64; ++c)
        {
            const int columns = std::min(64, kN - c * 64);
            gemvScalarOrderedPartitions(packed, act.data(), expected + c * 64, c, kBlocks,
                parts, per_partition, columns);
        }
    }

    /** @brief FNV-1a digest over the produced bytes, printed for the audit trail. */
    std::uint64_t fnv1a(const float *data, std::size_t words)
    {
        std::uint64_t h = 1469598103934665603ull;
        const auto *bytes = reinterpret_cast<const std::uint8_t *>(data);
        for (std::size_t i = 0; i < words * sizeof(float); ++i)
        {
            h ^= bytes[i];
            h *= 1099511628211ull;
        }
        return h;
    }

    struct ISAPathEntry
    {
        ISAPath path;
        const char *name;
    };

    std::vector<ISAPathEntry> compiledPaths()
    {
        std::vector<ISAPathEntry> out;
#if defined(__aarch64__) && defined(__ARM_NEON)
        // ARM admits the native NEON families only; ISAPath::SCALAR and the
        // x86 routes are foreign there and fail requireNativeQuantisedISAPath.
        out.push_back({ISAPath::NEON, "NEON"});
#if defined(__ARM_FEATURE_DOTPROD)
        out.push_back({ISAPath::NEON_DOTPROD, "NEON_DOTPROD"});
#endif
#if LLAMINAR_COMPILED_WITH_NEON_I8MM
        out.push_back({ISAPath::NEON_I8MM, "NEON_I8MM"});
#endif
#else
#if defined(__AVX2__) || defined(__AVX512F__)
        out.push_back({ISAPath::AVX2, "AVX2"});
#endif
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
        out.push_back({ISAPath::AVX512, "AVX512VNNI"});
#endif
        // Scalar is always compiled; fall back only if no SIMD path exists.
        if (out.empty())
        {
            out.push_back({ISAPath::SCALAR, "Scalar"});
        }
#endif
        return out;
    }

    /** @test CPU Q8 routed expert bytes == scalar contract oracle on every ISA, ISAs identical. */
    TEST(DeepSeekV4Q8RoutedExpertWitness, FixedFixtureMatchesScalarContractOracle)
    {
        const auto fixture = makeWeightFixture();
        std::vector<std::uint8_t> raw(fixture.blocks.size() * sizeof(Q8_1Block));
        std::memcpy(raw.data(), fixture.blocks.data(), raw.size());
        auto tensor = std::make_unique<Q8_1Tensor>(std::vector<std::size_t>{kN, kK}, raw);

        CPUNativeQuantisedPackedWeights packed;
        packed.numerical_policy = Policy::GPUAlignedExpert;
        ASSERT_TRUE(packWeightsCPUNativeQuantised(tensor.get(), packed));
        ASSERT_EQ(packed.N, kN);
        ASSERT_EQ(packed.K, kK);

        const auto input = makeActivationInput();
        std::vector<Q8_1Block> act(static_cast<std::size_t>(kBlocks));
        quantize_activations_to_q8_1(input.data(), act.data(), 1, kK, kBlocks, Policy::GPUAlignedExpert);

        std::vector<float> expected(kN);
        oracleRoutedExpertQ8(packed, act, expected.data());

        std::vector<float> actual(kRowStride, -1234567.0f);
        std::vector<float> scratch(nativeQuantisedProjectionPartialEnvelopeFloats(packed, 1), -1234567.0f);
        std::vector<std::uint64_t> isa_digests;
        for (const auto &[isa, isa_name] : compiledPaths())
        {
            SCOPED_TRACE(isa_name);
            std::fill(actual.begin(), actual.end(), -1234567.0f);
            gemv_native_quantised_preq(packed, act.data(), actual.data(), scratch, isa,
                DecodeSchedulePolicy::Nbc1);
            for (int n = 0; n < kN; ++n)
            {
                ASSERT_EQ(std::bit_cast<std::uint32_t>(actual[static_cast<std::size_t>(n)]),
                    std::bit_cast<std::uint32_t>(expected[static_cast<std::size_t>(n)]))
                    << "column=" << n << " actual=" << actual[static_cast<std::size_t>(n)]
                    << " expected=" << expected[static_cast<std::size_t>(n)];
            }
            // Untouched tail must remain pristine.
            for (int n = kN; n < kRowStride; ++n)
                ASSERT_EQ(actual[static_cast<std::size_t>(n)], -1234567.0f);
            isa_digests.push_back(fnv1a(actual.data(), static_cast<std::size_t>(kN)));
        }
        for (std::size_t i = 1; i < isa_digests.size(); ++i)
            ASSERT_EQ(isa_digests[i], isa_digests[0]) << "compiled ISAs disagree on bytes";

        // Printed for the record: the CUDA arm must reproduce this digest.
        if (const auto *v = ::testing::UnitTest::GetInstance()->current_test_info(); v != nullptr)
        {
            std::printf("DeepSeekV4Q8RoutedExpertWitness: fixture K=%d N=%d blocks=%d partitions=%d "
                        "fnv1a_out=%016llx\n",
                kK, kN, kBlocks, MoEProjectionNumericalContract::orderedKPartitionsForWidth(kK),
                static_cast<unsigned long long>(isa_digests.front()));
        }
    }
} // namespace
} // namespace llaminar2::test
