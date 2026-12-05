/**
 * @file Test__DeepSeekV4DSparkBlockAttentionReplay.cpp
 * @brief Replay captured packed input records through the CPU proposal attention operation.
 *
 * An external mathematical oracle fixes sink and RoPE semantics. Mutated
 * input records prove that an inactive slot is not read and a future block
 * row is intentionally visible, unlike ordinary causal target attention.
 */
#include "DeepSeekV4DSparkBlockAttentionReplay.generated.h"
#include "kernels/deepseek4/DeepSeekV4DSparkKernels.h"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <map>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace llaminar2::test
{
namespace
{
/** @return Decode complete packed bytes, never padding a damaged or incomplete fixture. */
std::vector<std::uint8_t> bytes(std::string_view hex, std::size_t exact)
{
    if (hex.size() != exact * 2) throw std::invalid_argument("wrong attention replay ring extent");
    std::vector<std::uint8_t> result(exact);
    for (std::size_t i = 0; i < exact; ++i)
    {
        unsigned value = 0;
        const auto *first = hex.data() + i * 2;
        const auto [end, error] = std::from_chars(first, first + 2, value, 16);
        if (error != std::errc{} || end != first + 2) throw std::invalid_argument("invalid attention replay byte");
        result[i] = static_cast<std::uint8_t>(value);
    }
    return result;
}
} // namespace

/** @test Independent packed oracle and immutable ring under replay, with visibility negative controls. */
TEST(DeepSeekV4DSparkBlockAttentionReplay, PackedPartialAndWrappedBlockVisibility)
{
    using namespace deepseek4;
    const auto source = nlohmann::json::parse(dsv4::kDSparkBlockAttentionReplay);
    ASSERT_EQ(source.at("schema"), "llaminar.deepseek4.dspark.block_attention.v1");
    const int dim = source.at("dim"), ropeDim = source.at("rope"), heads = source.at("heads");
    const int rows = source.at("rows"), window = source.at("window");
    const PackedKVEntryFormat format{dim, ropeDim};
    ASSERT_TRUE(format.valid());
    ASSERT_EQ(source.at("entry"), format.entryBytes());
    ASSERT_TRUE(rows > 1 && heads > 1 && window > 1);
    const auto rope = RopePolicy::make(ropeDim, source.at("base"), 0, 1.0f, 32.0f, 1.0f);
    const auto query = source.at("query").get<std::vector<float>>();
    const auto sinks = source.at("sinks").get<std::vector<float>>();
    ASSERT_EQ(query.size(), static_cast<std::size_t>(rows * heads * dim));
    ASSERT_EQ(sinks.size(), static_cast<std::size_t>(heads));
    std::map<std::string, std::vector<float>> outputs;
    constexpr float poison = -9876.5f;
    std::vector<float> scratch(static_cast<std::size_t>(dim * window) + 2, poison);
    const auto decoded = std::span(scratch).subspan(1, static_cast<std::size_t>(dim * window));
    for (const auto &c : source.at("cases"))
    {
        const auto name = c.at("name").get<std::string>();
        SCOPED_TRACE(name);
        ASSERT_TRUE(!outputs.contains(name));
        auto &out = outputs[name];
        out.assign(query.size(), poison);
        const auto positions = c.at("positions").get<std::vector<std::int32_t>>();
        ASSERT_EQ(positions.size(), static_cast<std::size_t>(rows));
        const auto ring = bytes(c.at("ring").get<std::string>(), static_cast<std::size_t>(format.entryBytes()) * window);
        const auto saved = ring;
        const auto temporary = c.at("temporary").get<std::vector<float>>();
        const auto expected = c.at("expected").get<std::vector<float>>();
        const auto slots = c.at("physical_slots").get<std::vector<int>>();
        ASSERT_EQ(slots.size(), static_cast<std::size_t>(std::min(positions.front(), window)));
        for (std::size_t i = 0; i < slots.size(); ++i) EXPECT_EQ(slots[i], static_cast<int>(i));
        ASSERT_EQ(temporary.size(), static_cast<std::size_t>(rows * dim));
        ASSERT_EQ(out.size(), expected.size());
        const auto beforeScratch = scratch;
        const DSparkBlockAttentionArgs args{.blockRows = rows, .heads = heads, .format = format, .window = window,
            .scale = source.at("scale"), .rope = rope, .positions = positions.data(), .query = query.data(),
            .blockKV = temporary.data(), .ring = ring.data(), .sinks = sinks.data(), .output = out.data()};
        const auto live = slots.size() * dim;
        if (live != 0)
        {
            EXPECT_THROW(runCPUDeepSeekV4DSparkBlockAttention(args, decoded.first(live - 1)), std::invalid_argument);
            EXPECT_EQ(scratch, beforeScratch);
            EXPECT_TRUE(std::ranges::all_of(out, [](float value) { return value == poison; }));
        }
        runCPUDeepSeekV4DSparkBlockAttention(args, decoded);
        for (std::size_t i = 0; i < out.size(); ++i)
        {
            ASSERT_TRUE(std::isfinite(out[i]) && std::isfinite(expected[i]));
            EXPECT_NEAR(out[i], expected[i], 3e-6f) << i;
        }
        EXPECT_EQ(scratch.front(), poison);
        EXPECT_TRUE(std::ranges::equal(std::span(scratch).subspan(1 + live),
                                       std::span(beforeScratch).subspan(1 + live)));
        EXPECT_EQ(ring, saved);
        const auto first = out;
        std::ranges::fill(out, poison);
        runCPUDeepSeekV4DSparkBlockAttention(args, decoded.first(live));
        EXPECT_EQ(out, first);
    }
    ASSERT_EQ(outputs.size(), 5u);
    EXPECT_EQ(outputs.at("partial"), outputs.at("inactive_poison"));
    const auto count = static_cast<std::size_t>(heads * dim);
    EXPECT_FALSE(std::ranges::equal(std::span(outputs.at("partial")).first(count),
                                    std::span(outputs.at("future_changed")).first(count)));
    EXPECT_NE(outputs.at("partial"), outputs.at("wrapped"));
}
} // namespace llaminar2::test
