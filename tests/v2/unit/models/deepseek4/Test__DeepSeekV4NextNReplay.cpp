/**
 * @file Test__DeepSeekV4NextNReplay.cpp
 * @brief Replay NextN context and proposal operations against the target's own attention law.
 *
 * Synthetic records, no model and no device. A proposal reads the committed
 * window and earlier proposals from two separate stores. The oracle is the
 * target kernel over the same keys as one history, so equality proves both the
 * visibility rule and that a discarded proposal leaves no trace in the ring.
 */
#include "kernels/deepseek4/DeepSeekV4KVFormat.h"
#include "kernels/deepseek4/DeepSeekV4NextNKernels.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace llaminar2::test
{
namespace
{
using namespace deepseek4;

constexpr int kHeads = 5, kDim = 128, kRope = 64, kWindow = 8, kPositions = 40, kSteps = 4;
const PackedKVEntryFormat kFormat{kDim, kRope};

/** @brief One deterministic history of quantized keys, queries and sinks, indexed by row position. */
struct History
{
    std::vector<float> keys = std::vector<float>(kPositions * kDim), queries = std::vector<float>(kPositions * kHeads * kDim);
    std::vector<float> sinks = std::vector<float>(kHeads);

    History()
    {
        std::mt19937 random(94);
        std::normal_distribution<float> normal(0.f, 0.7f);
        for (auto *values : {&keys, &queries, &sinks}) std::ranges::generate(*values, [&] { return normal(random); });
        // Keys must already be representable, as the latent projection's quantizer guarantees.
        std::vector<std::uint8_t> record(kFormat.entryBytes());
        for (int p = 0; p < kPositions; ++p)
        {
            qat::packKVEntry(kFormat, key(p), record.data());
            for (int d = 0; d < kDim; ++d) keys[static_cast<std::size_t>(p) * kDim + d] = qat::decodeKVChannel(kFormat, record.data(), d);
        }
    }
    const float *key(int position) const { return keys.data() + static_cast<std::size_t>(position) * kDim; }
    const float *query(int position) const { return queries.data() + static_cast<std::size_t>(position) * kHeads * kDim; }
};

RopePolicy rope() { return RopePolicy::make(kRope, 10000.f, 0, 1.f, 32.f, 1.f); }
float scale() { return 1.f / std::sqrt(static_cast<float>(kDim)); }

/** @brief Store rows [first, first + rows) through the production publication. */
void store(const History &h, std::vector<std::uint8_t> &ring, int first, int rows)
{
    std::vector<std::int32_t> positions(rows);
    std::iota(positions.begin(), positions.end(), first);
    std::vector<float> latent(static_cast<std::size_t>(rows) * kDim, 1e9f);
    for (int row = 0; row < rows; ++row)
        if (first + row >= 0) std::copy_n(h.key(first + row), kDim, latent.data() + static_cast<std::size_t>(row) * kDim);
    runCPUDeepSeekV4NextNStore({.rows = rows, .window = kWindow, .format = kFormat, .positions = positions.data(),
        .latent = latent.data(), .ring = ring.data()});
}

/** @return Ring after every row before `end` was committed one at a time. */
std::vector<std::uint8_t> committed(const History &h, int end)
{
    std::vector<std::uint8_t> ring(static_cast<std::size_t>(kWindow) * kFormat.entryBytes(), 0xA5);
    for (int p = 0; p < end; ++p) store(h, ring, p, 1);
    return ring;
}
} // namespace

/** @test Each proposal step equals the target law over one joined history, before and after the window wraps. */
TEST(DeepSeekV4NextNReplay, ProposalStepsMatchTargetAttentionAndNeverTouchTheRing)
{
    const History h;
    const auto target = createCPUDeepSeekV4Kernels();
    for (int first : {0, 1, 3, kWindow - 2, kWindow - 1, kWindow, kWindow + 3, 3 * kWindow + 5})
    {
        SCOPED_TRACE(first);
        const auto ring = committed(h, first);
        auto live = ring;
        std::vector<std::uint8_t> pending(static_cast<std::size_t>(kSteps) * kFormat.entryBytes(), 0x5A);
        std::vector<float> scratch(static_cast<std::size_t>(kWindow - 1) * kDim), out(kHeads * kDim), expected(kSteps * kHeads * kDim);
        std::vector<std::int32_t> positions(kSteps);
        std::iota(positions.begin(), positions.end(), first);
        target->sparseAttention({.extent = {kSteps, nullptr}, .heads = kHeads, .format = kFormat, .window = kWindow,
            .scale = scale(), .rope = rope(), .positions = positions.data(), .query = h.query(first), .chunkKV = h.key(first),
            .rawRing = ring.data(), .sinks = h.sinks.data(), .output = expected.data()}, nullptr);
        for (int step = 0; step < kSteps; ++step)
        {
            SCOPED_TRACE(step);
            const auto run = [&](const std::vector<std::uint8_t> &context, int pendingStep) {
                std::ranges::fill(out, -1.f);
                runCPUDeepSeekV4NextNAttention({.heads = kHeads, .window = kWindow, .format = kFormat, .scale = scale(),
                    .rope = rope(), .position = first + step, .step = pendingStep, .query = h.query(first + step),
                    .key = h.key(first + step), .ring = context.data(), .pending = pending.data(), .sinks = h.sinks.data(),
                    .output = out.data()}, scratch);
            };
            run(live, step);
            const auto proposed = out;
            EXPECT_TRUE(std::equal(proposed.begin(), proposed.end(), expected.begin() + step * kHeads * kDim));
            EXPECT_EQ(live, ring) << "a proposal wrote committed context";
            // The same row after its predecessors were accepted; the scratch record is restored below.
            const auto saved = pending;
            run(committed(h, first + step), 0);
            EXPECT_EQ(out, proposed) << "accepting the earlier proposals changed this row";
            pending = saved;
        }
    }
    std::vector<float> scratch(kDim), out(kHeads * kDim);
    std::vector<std::uint8_t> pending(kFormat.entryBytes());
    const auto ring = committed(h, 3);
    EXPECT_THROW(runCPUDeepSeekV4NextNAttention({.heads = kHeads, .window = kWindow, .format = kFormat, .scale = scale(),
        .rope = rope(), .position = 3, .step = 0, .query = h.query(3), .key = h.key(3), .ring = ring.data(),
        .pending = pending.data(), .sinks = h.sinks.data(), .output = out.data()}, scratch), std::invalid_argument);
}

/** @test Any split of the committed rows gives the same ring, and the row before the first token is not stored. */
TEST(DeepSeekV4NextNReplay, CommittedRingIsIndependentOfTransactionWidths)
{
    const History h;
    std::vector<std::uint8_t> initial(static_cast<std::size_t>(kWindow) * kFormat.entryBytes(), 0xA5);
    std::mt19937 random(7);
    for (int trial = 0; trial < 20; ++trial)
    {
        auto ring = initial;
        int position = -1; // The first committed target row only completes a row that does not exist.
        while (position < 30)
        {
            const int rows = std::min(30 - position, 1 + static_cast<int>(random() % kWindow));
            store(h, ring, position, rows);
            position += rows;
        }
        EXPECT_EQ(ring, committed(h, 30));
    }
    auto ring = initial;
    store(h, ring, -1, 1);
    EXPECT_EQ(ring, initial);
    EXPECT_THROW(store(h, ring, 0, kWindow + 1), std::invalid_argument);
    EXPECT_THROW(store(h, ring, -2, 1), std::invalid_argument);
}

/** @test The joint input uses the residual before each token, whether carried or captured in the same transaction. */
TEST(DeepSeekV4NextNReplay, JoinAlignsCarriedAndCapturedResiduals)
{
    constexpr int rows = 6, hc = 4, hidden = 32;
    constexpr float eps = 1e-6f;
    std::mt19937 random(3);
    std::normal_distribution<float> normal(0.f, 1.f);
    std::vector<float> embedding(rows * hidden), residual(rows * hc * hidden), gains(2 * hidden);
    for (auto *values : {&embedding, &residual, &gains}) std::ranges::generate(*values, [&] { return normal(random); });
    std::vector<std::int32_t> positions(rows);
    std::iota(positions.begin(), positions.end(), 4);
    std::vector<float> whole(rows * hc * 2 * hidden, -7.f);
    const auto join = [&](int first, int count, const float *leading, const float *rest, float *output) {
        runCPUDeepSeekV4NextNJoin({.rows = count, .hc = hc, .hidden = hidden, .normEps = eps, .positions = positions.data() + first,
            .embedding = embedding.data() + first * hidden, .leading = leading, .residuals = rest,
            .embeddingGain = gains.data(), .hiddenGain = gains.data() + hidden, .output = output});
    };
    join(0, rows, nullptr, residual.data(), whole.data());
    const auto rms = [&](const float *values) {
        double sum = 0;
        for (int d = 0; d < hidden; ++d) sum += static_cast<double>(values[d]) * values[d];
        return std::sqrt(sum / hidden + eps);
    };
    for (int row = 0; row < rows; ++row)
        for (int s = 0; s < hc; ++s)
            for (int d = 0; d < hidden; ++d)
            {
                const auto *joined = whole.data() + (row * hc + s) * 2 * hidden;
                const auto *e = embedding.data() + row * hidden, *r = residual.data() + (row * hc + s) * hidden;
                ASSERT_NEAR(joined[d], e[d] / rms(e) * gains[d], 2e-6);
                ASSERT_NEAR(joined[hidden + d], r[d] / rms(r) * gains[hidden + d], 2e-6);
            }
    // A transaction after k rows carries residual k - 1 and captures the rest.
    for (int split = 0; split < rows; ++split)
    {
        std::vector<float> parts(whole.size(), -7.f);
        if (split) join(0, split, nullptr, residual.data(), parts.data());
        const auto *carried = residual.data() + split * hc * hidden;
        join(split, rows - split, carried, rows - split > 1 ? carried + hc * hidden : nullptr, parts.data() + split * hc * 2 * hidden);
        EXPECT_EQ(parts, whole) << split;
    }
    positions = {-1, 0, 1, 2, 3, 4};
    std::vector<float> start(whole.size(), -7.f);
    std::vector<float> poison(hc * hidden, std::nanf(""));
    join(0, rows, poison.data(), residual.data(), start.data());
    // That row is never stored. It must be defined, and must not read the absent residual.
    for (int part = 1; part < 2 * hc; ++part)
        EXPECT_TRUE(std::equal(start.begin(), start.begin() + hidden, start.begin() + part * hidden));
    EXPECT_TRUE(std::none_of(start.begin(), start.end(), [](float v) { return std::isnan(v); }));
}
} // namespace llaminar2::test
