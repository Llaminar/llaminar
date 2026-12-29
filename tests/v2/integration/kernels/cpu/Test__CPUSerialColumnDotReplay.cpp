/**
 * @file Test__CPUSerialColumnDotReplay.cpp
 * @brief Column-parallel dot products keep every bit of the one-output loop.
 *
 * The expected values come from a loop written out here, not from the scalar path of the header. Every storage format
 * runs on every instruction set this CPU has, with partial column tiles, partial weight groups at the end of a buffer,
 * several activation rows and unaligned weights. Bytes around the live outputs must stay untouched.
 */
#include "kernels/cpu/gemm/CPUSerialColumnDot.h"
#include "kernels/deepseek4/DeepSeekV4Kernels.h"

#include <gtest/gtest.h>

#include <array>
#include <cstring>
#include <omp.h>
#include <random>
#include <vector>

namespace
{
using namespace llaminar2;
namespace columns = llaminar2::cpu_serial_columns;
using columns::Step;
using columns::Weight;

/** @return Exact value of a finite binary16 number. */
float half(std::uint16_t bits)
{
    const int exponent = (bits >> 10) & 31, fraction = bits & 1023;
    const float value = exponent ? std::ldexp(static_cast<float>(1024 + fraction), exponent - 25)
                                 : std::ldexp(static_cast<float>(fraction), -24);
    return bits >> 15 ? -value : value;
}

/** @brief One weight matrix in its stored bytes and as the exact FP32 numbers they mean. */
struct Matrix
{
    std::vector<std::uint8_t> bytes; ///< Rows without gaps, the last one ending at the end of the buffer.
    std::vector<float> values;       ///< FP32 numbers; for Q8_0 the integers of each block.
    std::vector<float> scales;       ///< Q8_0 block scales.
};

Matrix randomMatrix(Weight format, int outputs, int k, std::mt19937 &random)
{
    Matrix m;
    std::normal_distribution<float> normal(0.0f, 0.3f);
    const auto append = [&](const void *data, std::size_t size) {
        const auto *begin = static_cast<const std::uint8_t *>(data);
        m.bytes.insert(m.bytes.end(), begin, begin + size);
    };
    for (int o = 0; o < outputs; ++o)
        for (int i = 0; i < k; ++i)
        {
            if (format == Weight::Q8_0)
            {
                if (i % 32 == 0)
                {
                    // Every eleventh block has a subnormal scale.
                    const auto scale = static_cast<std::uint16_t>(random() % 11 ? 0x1000 + random() % 0x1800 : 1 + random() % 1023);
                    append(&scale, 2);
                    m.scales.push_back(half(scale));
                }
                const auto q = static_cast<std::int8_t>(static_cast<int>(random() % 256) - 128);
                append(&q, 1);
                m.values.push_back(q);
                continue;
            }
            const float value = normal(random);
            std::uint32_t word;
            std::memcpy(&word, &value, 4);
            const auto upper = static_cast<std::uint16_t>(word >> 16);
            const auto small = static_cast<std::uint16_t>((random() & 0x83ff) | (random() % 9) << 11); // from subnormal up
            if (format == Weight::FP32) append(&value, 4), m.values.push_back(value);
            else if (format == Weight::BF16)
            {
                append(&upper, 2);
                word &= 0xffff0000u;
                float exact;
                std::memcpy(&exact, &word, 4);
                m.values.push_back(exact);
            }
            else append(&small, 2), m.values.push_back(half(small));
        }
    return m;
}

/** @return The next partial sum. A volatile product cannot be fused with the addition. */
float next(Step step, float x, float y, float sum)
{
    if (step == Step::Fused) return std::fma(x, y, sum);
    volatile float product = x * y;
    return sum + product;
}

/** @return The defining serial chain of one output. */
float reference(Weight format, Step step, const Matrix &m, int output, int k, const float *a)
{
    const float *w = m.values.data() + static_cast<std::size_t>(output) * k;
    float sum = 0.0f;
    if (format != Weight::Q8_0)
    {
        for (int i = 0; i < k; ++i) sum = next(step, a[i], w[i], sum);
        return sum;
    }
    for (int block = 0; block < k / 32; ++block)
    {
        float partial = 0.0f;
        for (int i = 32 * block; i < 32 * block + 32; ++i) partial = next(step, w[i], a[i], partial);
        sum = next(step, m.scales[static_cast<std::size_t>(output) * (k / 32) + block], partial, sum);
    }
    return sum;
}

std::vector<float> activations(int rows, int k, std::mt19937 &random)
{
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> a(static_cast<std::size_t>(rows) * k);
    for (auto &x : a) x = normal(random);
    return a;
}

std::vector<ISALevel> instructionSets()
{
    std::vector<ISALevel> sets{ISALevel::Scalar};
    if (activeISALevel() >= ISALevel::AVX2) sets.push_back(ISALevel::AVX2);
    if (activeISALevel() >= ISALevel::AVX512) sets.push_back(ISALevel::AVX512);
    return sets;
}

template <Weight Format, Step Rounding>
void sweep()
{
    std::mt19937 random(0x434f4c55);
    constexpr float guard = -7531.25f;
    for (const int k : {0, 1, 2, 15, 16, 17, 31, 32, 33, 64, 95, 96, 160, 1024})
    {
        if (Format == Weight::Q8_0 && k % 32) continue;
        const auto m = randomMatrix(Format, columns::kMaxLanes, k, random);
        const auto a = activations(columns::kMaxRows, k, random);
        // One byte in front makes every weight row unaligned; the end of the buffer is the end of the last row.
        std::vector<std::uint8_t> weights(1, 0);
        weights.insert(weights.end(), m.bytes.begin(), m.bytes.end());
        for (const auto isa : instructionSets())
            for (int live = 1; live <= columns::lanes(isa); ++live)
                for (int rows = 1; rows <= columns::kMaxRows; ++rows)
                {
                    SCOPED_TRACE(::testing::Message() << "k=" << k << " isa=" << static_cast<int>(isa) << " outputs=" << live << " rows=" << rows);
                    const std::size_t stride = columns::kMaxLanes + 3;
                    std::vector<float> out(columns::kMaxRows * stride, guard);
                    // The last live outputs of the matrix, so a read past them leaves the buffer.
                    const int first = columns::kMaxLanes - live;
                    columns::dot<Format, Rounding>(isa, a.data(), k, rows, weights.data() + 1 + columns::rowBytes<Format>(k) * first,
                        columns::rowBytes<Format>(k), live, k, out.data(), stride);
                    for (int r = 0; r < columns::kMaxRows; ++r)
                        for (std::size_t j = 0; j < stride; ++j)
                        {
                            const bool written = r < rows && j < static_cast<std::size_t>(live);
                            const float expected = written
                                ? reference(Format, Rounding, m, first + static_cast<int>(j), k, a.data() + static_cast<std::size_t>(r) * k) : guard;
                            ASSERT_EQ(std::memcmp(&out[r * stride + j], &expected, 4), 0)
                                << "row " << r << " output " << j << ": " << out[r * stride + j] << " instead of " << expected;
                        }
                }
    }
}

template <Step Rounding>
void sweepFormats()
{
    sweep<Weight::FP32, Rounding>();
    sweep<Weight::BF16, Rounding>();
    sweep<Weight::FP16, Rounding>();
    sweep<Weight::Q8_0, Rounding>();
}

TEST(CPUSerialColumnDotReplay, FusedStepsKeepTheSerialChain) { sweepFormats<Step::Fused>(); }
TEST(CPUSerialColumnDotReplay, SeparateStepsKeepTheSerialChain) { sweepFormats<Step::Separate>(); }

/** @test The chains are different functions: a kernel with the wrong rounding cannot pass the sweeps. */
TEST(CPUSerialColumnDotReplay, TheRoundingOfAStepIsObservable)
{
    std::mt19937 random(0x53544550);
    constexpr int k = 1024;
    const auto m = randomMatrix(Weight::FP32, 1, k, random);
    const auto a = activations(1, k, random);
    EXPECT_NE(reference(Weight::FP32, Step::Fused, m, 0, k, a.data()), reference(Weight::FP32, Step::Separate, m, 0, k, a.data()));
}

/**
 * @test The grouped output projection: any row count, thread count and partial tile gives the serial chain of each row.
 * Its products are rounded before they are added. Ordinary decode has these bits too, so they may not change.
 */
TEST(CPUSerialColumnDotReplay, GroupedProjectionKeepsTheSerialChain)
{
    using deepseek4::WeightFormat;
    const auto kernels = deepseek4::createCPUDeepSeekV4Kernels();
    const int threads = omp_get_max_threads();
    std::mt19937 random(0x47524f55);
    constexpr std::array formats{std::pair{WeightFormat::FP32, Weight::FP32}, std::pair{WeightFormat::BF16, Weight::BF16},
                                 std::pair{WeightFormat::Q8_0, Weight::Q8_0}};
    for (const auto &[stored, format] : formats)
        for (const int groups : {1, 3})
            for (const int rank : {1, 7, 16, 33})
                for (const int rows : {1, 2, 4, 6, 9, 19, 64})
                {
                    constexpr int width = 96;
                    SCOPED_TRACE(::testing::Message() << "format=" << static_cast<int>(stored) << " groups=" << groups << " rank=" << rank << " rows=" << rows);
                    const auto m = randomMatrix(format, groups * rank, width, random);
                    const auto x = activations(rows * groups, width, random);
                    std::vector<float> expected;
                    for (int r = 0; r < rows; ++r)
                        for (int o = 0; o < groups * rank; ++o)
                            expected.push_back(reference(format, Step::Separate, m, o, width, x.data() + static_cast<std::size_t>(r * groups + o / rank) * width));
                    for (const int team : {1, 3, 8})
                    {
                        omp_set_num_threads(team);
                        std::vector<float> out(expected.size() + 1, 99.0f);
                        kernels->groupedProjection({{rows, nullptr}, groups, rank, width, stored, m.bytes.data(), x.data(), out.data()}, nullptr);
                        EXPECT_EQ(std::memcmp(out.data(), expected.data(), expected.size() * 4), 0) << "threads=" << team;
                        EXPECT_EQ(out.back(), 99.0f);
                    }
                }
    omp_set_num_threads(threads);
}
} // namespace
