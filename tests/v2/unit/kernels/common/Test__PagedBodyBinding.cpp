/**
 * @file Test__PagedBodyBinding.cpp
 * @brief A serving body is refused before capture if its layers cannot share one bank, pool and control kernel.
 */
#include "kernels/common/PagedBodyRecorder.h"

#include <gtest/gtest.h>

namespace
{
using namespace llaminar2;
using namespace llaminar2::paged_attention;

/** Addresses are only compared here, never read. */
PagedBodyBinding valid()
{
    static std::uint8_t pool[1];
    static serving_pages::PageEntry table[1];
    static DecodeWork decode;
    static std::uint32_t seats[1];
    static float bank[1];
    Layer layer{};
    layer.section = {.pool = pool, .table = table, .frame_bytes = 1024, .pages_per_request = 4, .page_rows = 64};
    layer.heads = {12, 2, 128, 6};
    return {.layers = {layer, layer}, .decode = &decode, .summaries = {bank, bank, bank}, .seats = seats, .rows = 3};
}

TEST(Test__PagedBodyBinding, AcceptsADecodeBodyAndAPieceOfAPrompt)
{
    auto b = valid();
    EXPECT_EQ(validatePagedBodyBinding(b), "");
    static PrefillWork piece;
    b.decode = nullptr;
    b.piece = &piece;
    b.summaries = {};
    b.rows = 512;
    EXPECT_EQ(validatePagedBodyBinding(b), "") << "a piece has no summaries and may have more rows than a step has requests";
}

TEST(Test__PagedBodyBinding, AModelWithItsOwnStateNeedsNoAttentionLayers)
{
    static float bank[1];
    auto b = valid();
    const auto section = b.layers.front().section;
    b.layers.clear();
    b.summaries = {};
    b.model = PagedModelState{{{section.pool, 584, 4}, {section.pool, 584, 128}}, {bank, bank}, section.table, 4096, 4, 256};
    EXPECT_EQ(validatePagedBodyBinding(b), "");
    const auto refused = [&](auto change) {
        auto c = b;
        change(c);
        return !validatePagedBodyBinding(c).empty();
    };
    EXPECT_TRUE(refused([](auto &c) { c.layers = valid().layers; })) << "both kinds of state";
    EXPECT_TRUE(refused([](auto &c) { c.model->page_tokens = 192; })) << "half a row of 128 tokens";
    EXPECT_TRUE(refused([](auto &c) { c.model->regions[1] = nullptr; }));
    EXPECT_TRUE(refused([](auto &c) { c.model->table = nullptr; }));
    EXPECT_TRUE(refused([](auto &c) { c.seats = nullptr; }));
}

TEST(Test__PagedBodyBinding, RefusesWhatOneBodyCannotShare)
{
    static PrefillWork piece;
    static std::uint8_t other_pool[1];
    const auto refused = [](auto change) {
        auto b = valid();
        change(b);
        return !validatePagedBodyBinding(b).empty();
    };
    EXPECT_TRUE(refused([](auto &b) { b.layers.clear(); }));
    EXPECT_TRUE(refused([](auto &b) { b.decode = nullptr; }));
    EXPECT_TRUE(refused([](auto &b) { b.piece = &piece; }));
    EXPECT_TRUE(refused([](auto &b) { b.rows = 0; }));
    EXPECT_TRUE(refused([](auto &b) { b.rows = DecodeWork::kMaxRows + 1; }));
    EXPECT_TRUE(refused([](auto &b) { b.summaries.total = nullptr; }));
    EXPECT_TRUE(refused([](auto &b) { b.seats = nullptr; }));
    EXPECT_TRUE(refused([](auto &b) { b.layers[1].heads.keys = 1; }));
    EXPECT_TRUE(refused([](auto &b) { b.layers[1].heads.width = 64; }));
    EXPECT_TRUE(refused([](auto &b) { b.layers[1].section.pool = other_pool; }));
    EXPECT_TRUE(refused([](auto &b) { b.layers[1].section.frame_bytes = 2048; }));
    EXPECT_TRUE(refused([](auto &b) { b.layers[1].section.table = nullptr; }));
}
} // namespace
