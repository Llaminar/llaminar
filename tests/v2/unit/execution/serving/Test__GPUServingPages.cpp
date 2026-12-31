/**
 * @file Test__GPUServingPages.cpp
 * @brief Pages of the GPU pool hold the bytes of the native storage layout, for every codec and without overlap.
 */
#include "execution/config/GPUServingSelection.h"
#include "execution/serving/GPUServingCodecTables.h"
#include "execution/serving/GPUServingGeometry.h"
#include "execution/serving/GPUServingRecurrentStateBank.h"

#include "kernels/cpu/turboquant/TurboQuantContext.h"
#include "kernels/deepseek4/DeepSeekV4PagedEntries.h"
#include "models/deepseek4/DeepSeekV4BufferLayout.h"
#include "models/deepseek4/DeepSeekV4ServingSeats.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <span>
#include <stdexcept>
#include <vector>

namespace
{
using namespace llaminar2;
using paged_attention::Codec;

TEST(Test__GPUServingPages, EverySectionHoldsTheRowsOfItsLayer)
{
    struct Case { KVCacheFamily family; KVStorageFormat format; Codec codec; };
    for (const auto &c : std::vector<Case>{{KVCacheFamily::AttentionOnly, KVStorageFormat::FP32, Codec::FP32}, {KVCacheFamily::Hybrid, KVStorageFormat::FP16, Codec::FP16},
             {KVCacheFamily::AttentionOnly, KVStorageFormat::BF16, Codec::BF16}, {KVCacheFamily::Hybrid, KVStorageFormat::Q8_1, Codec::Q8_1},
             {KVCacheFamily::AttentionOnly, KVStorageFormat::Q8_1, Codec::AnchoredQ8_1}, {KVCacheFamily::AttentionOnly, KVStorageFormat::TQ4, Codec::AnchoredTQ4},
             {KVCacheFamily::AttentionOnly, KVStorageFormat::TQ8, Codec::AnchoredTQ8}})
        for (const int width : {64, 128, 256})
            for (const int tokens : {16, 64, 256})
            {
                const GPUServingAttention a{.family = c.family, .format = c.format, .layers = 3, .query_heads = 12, .kv_heads = 2, .head_dim = width};
                const auto pages = GPUServingPages::of(a, tokens, DeviceId::cuda(0));
                const auto native = KVNativeStorageLayout::resolve(c.family, 2, width, c.format, DeviceId::cuda(0));
                ASSERT_EQ(pages.layers.size(), 3u);
                ASSERT_EQ(pages.sections.size(), 3u);
                std::uint64_t end = 0;
                for (int i = 0; i < 3; ++i)
                {
                    const auto &s = pages.sections[i];
                    const auto &l = pages.layers[i];
                    EXPECT_EQ(l.codec, c.codec);
                    EXPECT_GE(s.offset, end) << "sections overlap";
                    EXPECT_EQ(s.offset % 256, 0u);
                    end = s.offset + s.lead_bytes + std::uint64_t(tokens) * s.row_bytes;
                    // What a tier or an archive stores is lead and rows, without the padding of a frame.
                    EXPECT_EQ(end - s.offset, native.archivePayload(tokens).totalBytes());
                    EXPECT_EQ(l.section.rows_offset, s.offset + s.lead_bytes);
                    EXPECT_EQ(l.section.basis_bytes, native.request_basis_bytes);
                    EXPECT_EQ(l.section.key_head_bytes * 2, native.key_position_bytes);
                    EXPECT_EQ(l.section.value_offset + l.section.value_head_bytes * 2, l.section.row_bytes);
                    EXPECT_EQ(l.heads.per_key, 6);
                }
                EXPECT_LE(end, pages.frame_bytes);
            }
}

/** @test Compressed rows of DeepSeek-V4: each layer has the sections that its graph names, and a page ends with a whole row in each. */
TEST(Test__GPUServingPages, AModelWithItsOwnStateHasASectionForEachKindOfRow)
{
    DeepSeekV4MemoryGeometry model;
    model.window = 128; model.head_dim = 512; model.rope_dim = 64; model.index_head_dim = 128;
    model.compress_ratios = {0, 4, 128, 4};
    model.layers = 4;
    const auto state = model.servingState();
    const int tokens = servingPageTokens(64, state.sections);
    ASSERT_EQ(tokens, 128);
    const auto pages = GPUServingPages::of(state, tokens, DeviceId::cuda(0));
    EXPECT_TRUE(pages.layers.empty());
    ASSERT_EQ(pages.sections.size(), 5u);
    const auto entry = static_cast<std::uint32_t>(model.kvFormat().entryBytes()), key = static_cast<std::uint32_t>(model.indexerFormat().entryBytes());
    EXPECT_EQ(entry, 584u);
    std::uint64_t end = 0;
    for (int layer = 0; layer < 4; ++layer)
    {
        const auto at = model.servingLayer(layer);
        const auto ratio = model.compress_ratios[layer];
        EXPECT_EQ(at.pool >= 0, ratio != 0);
        EXPECT_EQ(at.indexer >= 0, ratio == 4);
        for (const auto &[index, bytes] : {std::pair{at.pool, entry}, {at.indexer, key}})
        {
            if (index < 0) continue;
            const auto &s = pages.sections.at(index);
            EXPECT_EQ(s.offset % 256, 0u);
            EXPECT_GE(s.offset, end) << "sections overlap";
            EXPECT_EQ(s.row_bytes, bytes);
            EXPECT_EQ(s.row_tokens, ratio);
            end = s.offset + std::uint64_t(tokens / ratio) * s.row_bytes;
        }
    }
    EXPECT_LE(end, pages.frame_bytes);
    EXPECT_THROW((void)GPUServingPages::of(state, 64, DeviceId::cuda(0)), std::invalid_argument) << "half a row of a layer with ratio 128";
    EXPECT_THROW((void)GPUServingPages::of(ModelServingState{}, 128, DeviceId::cuda(0)), std::invalid_argument);
    EXPECT_THROW((void)GPUServingPages::of(state, 128, DeviceId::cpu()), std::invalid_argument);
}

/** @test Every compressed row of every seat has a place of its own, inside the section and the frame that the table names. */
TEST(Test__GPUServingPages, CompressedRowsAreFoundThroughThePageTable)
{
    using namespace serving_pages;
    DeepSeekV4MemoryGeometry model;
    model.window = 128; model.head_dim = 512; model.rope_dim = 64; model.index_head_dim = 128;
    model.compress_ratios = {4, 128};
    model.layers = 2;
    constexpr std::uint32_t kTokens = 256, kSeats = 3, kPages = 5;
    const auto pages = GPUServingPages::of(model.servingState(), kTokens, DeviceId::cuda(0));
    std::vector<PageEntry> table(kSeats * kPages);
    // Frames in an order that has nothing to do with seats or pages.
    for (std::uint32_t i = 0; i < table.size(); ++i) table[i] = PageEntry::make(PagePlace::Resident, (i * 7u + 3u) % table.size());
    auto *const frames = reinterpret_cast<std::uint8_t *>(std::uintptr_t(1) << 40); // Only addresses are computed.
    std::vector<std::pair<std::uint64_t, std::uint64_t>> places;
    for (int layer = 0; layer < 2; ++layer)
    {
        const auto at = model.servingLayer(layer);
        const std::uint32_t ratio = model.compress_ratios[layer];
        for (const int index : {at.pool, at.indexer})
        {
            if (index < 0) continue;
            const auto &s = pages.sections.at(index);
            const auto entries = deepseek4::PagedEntries::of(frames, s.offset, pages.frame_bytes, table.data(), kPages, s.row_bytes, kTokens, ratio);
            ASSERT_NE(entries.table, nullptr);
            const std::uint32_t per_page = kTokens / ratio;
            for (std::uint32_t seat = 0; seat < kSeats; ++seat)
                for (std::uint32_t k = 0; k < kPages * per_page; ++k)
                {
                    ASSERT_TRUE(entries.readable(seat, k));
                    const auto place = static_cast<std::uint64_t>(entries.at(seat, k) - frames);
                    ASSERT_EQ(place, table[seat * kPages + k / per_page].index() * pages.frame_bytes + s.offset + k % per_page * s.row_bytes);
                    places.push_back({place, place + s.row_bytes});
                }
            EXPECT_FALSE(entries.readable(0, kPages * per_page)) << "behind the context";
        }
    }
    std::ranges::sort(places);
    for (std::size_t i = 1; i < places.size(); ++i) ASSERT_LE(places[i - 1].second, places[i].first) << "two rows share bytes";
    table[1] = PageEntry::make(PagePlace::Absent, 0);
    const auto entries = deepseek4::PagedEntries::of(frames, 0, pages.frame_bytes, table.data(), kPages, 584, kTokens, 4);
    EXPECT_TRUE(entries.readable(0, 63));
    EXPECT_FALSE(entries.readable(0, 64)) << "a page without a frame";
    EXPECT_EQ(deepseek4::PagedEntries::of(frames, 0, pages.frame_bytes, table.data(), kPages, 584, 192, 4).table, nullptr) << "48 rows of a page are no power of two";
}

/** @test A layer finds its own regions and sections in the memory of a session, whatever layers come before it. */
TEST(Test__GPUServingPages, EveryLayerFindsItsOwnState)
{
    DeepSeekV4MemoryGeometry model;
    model.window = 128; model.head_dim = 512; model.rope_dim = 64; model.index_head_dim = 128;
    model.compress_ratios = {0, 4, 128, 4};
    model.layers = 4;
    const auto pages = GPUServingPages::of(model.servingState(), 256, DeviceId::cuda(0));
    static serving_pages::PageEntry table[1];
    static std::uint32_t seat[1];
    auto *const frames = reinterpret_cast<std::uint8_t *>(std::uintptr_t(1) << 40); // Only addresses are computed.
    PagedBodyBinding body{.seats = seat, .rows = 3};
    body.model = PagedModelState{.table = table, .frame_bytes = pages.frame_bytes, .pages_per_request = 1, .page_tokens = 256};
    for (const auto &s : pages.sections) body.model->sections.push_back({frames + s.offset, s.row_bytes, s.row_tokens});
    const auto regions = model.servingState().regions;
    ASSERT_EQ(regions.size(), 1u + 5u + 3u + 5u);
    for (std::size_t i = 0; i < regions.size(); ++i) body.model->regions.push_back(reinterpret_cast<float *>((i + 1) << 20));
    const auto region = [&](std::size_t i) { return body.model->regions[i]; };
    const std::size_t first[]{0, 1, 6, 9};
    const int section[]{-1, 0, 2, 3};
    for (int layer = 0; layer < 4; ++layer)
    {
        const auto s = deepSeekV4ServingSeats(model, body, layer);
        const std::size_t r = first[layer];
        EXPECT_EQ(s.seat, seat);
        EXPECT_EQ(s.ring, reinterpret_cast<std::uint8_t *>(region(r)));
        EXPECT_EQ(s.attention.kv, layer ? region(r + 1) : nullptr);
        EXPECT_EQ(s.attention.score, layer ? region(r + 2) : nullptr);
        EXPECT_EQ(s.attention.entries.section, layer ? frames + pages.sections[section[layer]].offset : nullptr);
        const bool indexed = model.compress_ratios[layer] == 4;
        EXPECT_EQ(s.indexer.kv, indexed ? region(r + 3) : nullptr);
        EXPECT_EQ(s.indexer.score, indexed ? region(r + 4) : nullptr);
        EXPECT_EQ(s.indexer.entries.section, indexed ? frames + pages.sections[section[layer] + 1].offset : nullptr);
    }
    EXPECT_THROW((void)deepSeekV4ServingSeats(model, body, 4), std::invalid_argument);
    auto other = body;
    other.model->regions.pop_back();
    EXPECT_THROW((void)deepSeekV4ServingSeats(model, other, 0), std::invalid_argument);
    other = body;
    other.width = 2;
    EXPECT_EQ(deepSeekV4ServingSeats(model, other, 0).seat, seat);
    other.width = 0;
    EXPECT_THROW((void)deepSeekV4ServingSeats(model, other, 0), std::invalid_argument);
}

TEST(Test__GPUServingPages, CodecTablesAreThoseOfTheRing)
{
    constexpr int kContext = 1000, kLayers = 3, kHeads = 2, kWidth = 64;
    const TurboQuantContext rotations(kWidth);
    const GPUServingCodecParameters model{.rope_theta = 1000000.0f, .rotary_width = 32, .turboquant = &rotations};
    for (const auto codec : {Codec::FP16, Codec::Q8_1, Codec::AnchoredQ8_1, Codec::AnchoredTQ4, Codec::AnchoredTQ8})
    {
        const auto t = GPUServingCodecTables::of(codec, kContext, kLayers, kHeads, kWidth, model);
        const auto priced = GPUServingCodecExtents::of(codec, kContext, kLayers, kHeads, kWidth);
        EXPECT_LE(t.rope_low.size(), priced.rope_low);
        EXPECT_LE(t.rope_high.size(), priced.rope_high);
        EXPECT_EQ(t.rotation.size(), priced.rotation);
        EXPECT_EQ(t.codes.size(), priced.codes);
        EXPECT_EQ(t.rope_low.empty(), !paged_attention::isAnchored(codec));
        if (t.rope_low.empty()) continue;
        ASSERT_EQ(t.rope_pairs, 16);
        // Both tables together turn by the angle of any position.
        for (const int position : {0, 1, 255, 256, 257, 999})
            for (const int pair : {0, 1, 15})
            {
                const auto *low = &t.rope_low[(position % 256 * 16 + pair) * 2], *high = &t.rope_high[(position / 256 * 16 + pair) * 2];
                const double angle = position * std::pow(1000000.0, -2.0 * pair / 32);
                EXPECT_NEAR(low[0] * high[0] - low[1] * high[1], std::cos(angle), 3e-7);
                EXPECT_NEAR(low[1] * high[0] + low[0] * high[1], std::sin(angle), 3e-7);
            }
        if (t.rotation.empty()) continue;
        for (int layer = 0; layer < kLayers; ++layer)
            for (int head = 0; head < kHeads; ++head)
            {
                const auto &want = rotations.for_layer(layer).for_layer(head).rotation().matrix;
                EXPECT_TRUE(std::ranges::equal(want, std::span(t.rotation).subspan((layer * kHeads + head) * kWidth * kWidth, kWidth * kWidth)));
            }
    }
    auto missing = model;
    missing.turboquant = nullptr;
    EXPECT_THROW((void)GPUServingCodecTables::of(Codec::AnchoredTQ4, kContext, 1, 1, kWidth, missing), std::invalid_argument);
    missing.rotary_width = 0;
    EXPECT_THROW((void)GPUServingCodecTables::of(Codec::AnchoredQ8_1, kContext, 1, 1, kWidth, missing), std::invalid_argument);
}

TEST(Test__GPUServingPages, WhatTheKernelsDoNotHaveIsRefused)
{
    const GPUServingAttention good{.layers = 1, .query_heads = 4, .kv_heads = 2, .head_dim = 64};
    const auto refused = [&](auto change, int tokens = 64) {
        auto a = good;
        change(a);
        EXPECT_THROW((void)GPUServingPages::of(a, tokens, DeviceId::cuda(0)), std::invalid_argument);
    };
    EXPECT_NO_THROW((void)GPUServingPages::of(good, 64, DeviceId::rocm(0))) << "one layout for both backends";
    refused([](auto &) {}, 24);
    refused([](auto &) {}, 0);
    refused([](auto &a) { a.query_heads = 5; });
    refused([](auto &a) { a.layers = 0; });
    refused([](auto &a) { a.format = KVStorageFormat::Q16_1; });
    refused([](auto &a) { a.format = KVStorageFormat::TQ4; a.head_dim = 96; });
    refused([](auto &a) { a.family = KVCacheFamily::Hybrid; a.format = KVStorageFormat::Q8_1; a.head_dim = 80; });
    EXPECT_THROW((void)GPUServingPages::of(good, 64, DeviceId::cpu()), std::invalid_argument);
}

TEST(Test__GPUServingPages, ASessionTakesThePagesThatFit)
{
    GPUServingGeometry g;
    g.seats = 4; g.context = 4000; g.page_rows = 64; g.most_chunk_rows = 512; g.most_steps = 8; g.vocabulary = 1000;
    g.pages = GPUServingPages::of({.format = KVStorageFormat::FP16, .layers = 2, .query_heads = 4, .kv_heads = 2, .head_dim = 64}, 64, DeviceId::cuda(0));
    ASSERT_EQ(g.pagesPerRequest(), 63u) << "the last page of this context is not full";
    const auto everything = [&] { return g.frameBytes() + g.controlBytes(); };
    ASSERT_TRUE(g.fit(std::size_t(1) << 40, 500));
    EXPECT_EQ(g.frames, 500u) << "more pages than useful are not taken";
    const std::size_t all = everything();
    for (const std::size_t bytes : {all - 1, all - g.pages.frame_bytes * 100, all - g.pages.frame_bytes * 400})
    {
        ASSERT_TRUE(g.fit(bytes, 500));
        EXPECT_LE(everything(), bytes);
        ++g.frames;
        EXPECT_GT(everything(), bytes) << "one more page would have fit";
        --g.frames;
        EXPECT_EQ(g.refusal(), "");
    }
    g.frames = 63;
    const std::size_t one = everything();
    EXPECT_TRUE(g.fit(one, 500));
    EXPECT_FALSE(g.fit(one - 1, 500)) << "a request with a full context must fit";
    EXPECT_FALSE(g.fit(0, 500));
}

/** @test Saved states are optional: they never take the memory that the pages of one full context need. */
TEST(Test__GPUServingPages, SavedStatesTakeOnlyWhatOneContextLeaves)
{
    GPUServingGeometry g;
    g.seats = 4; g.context = 4000; g.page_rows = 64; g.most_chunk_rows = 512; g.most_steps = 8; g.vocabulary = 1000;
    g.pages = GPUServingPages::of({.format = KVStorageFormat::FP16, .layers = 2, .query_heads = 4, .kv_heads = 2, .head_dim = 64}, 64, DeviceId::cuda(0));
    g.reuses_prefixes = true;
    g.state_bytes = 1u << 20; g.state_spans = 2;
    const auto [pages, others] = g.leastBytes();
    const std::size_t least = pages + others;
    const auto everything = [&] { return g.frameBytes() + g.controlBytes() + g.checkpointBytes(); };
    EXPECT_FALSE(g.fit(least - 1, 500, 64));
    ASSERT_TRUE(g.fit(least, 500, 64)) << "enough for one context is enough to start";
    EXPECT_EQ(g.checkpoints, 0u);
    EXPECT_EQ(g.frames, g.pagesPerRequest());
    for (const std::size_t more : {std::size_t(4) * g.state_bytes, std::size_t(41) * g.state_bytes, std::size_t(4000) * g.state_bytes})
    {
        ASSERT_TRUE(g.fit(least + more, 500, 64));
        EXPECT_EQ(g.checkpoints, std::min<std::size_t>(more / 4 / g.state_bytes, 64)) << more;
        EXPECT_GE(g.frames, g.pagesPerRequest());
        EXPECT_LE(everything(), least + more);
        EXPECT_EQ(g.refusal(), "");
    }
    g.reuses_prefixes = false;
    ASSERT_TRUE(g.fit(least + 400 * g.state_bytes, 500, 64));
    EXPECT_EQ(g.checkpoints, 0u) << "nobody would read them";
}

TEST(Test__GPUServingPages, TheRouteSaysWhatIsMissing)
{
    const GPUServingFacts good{.serving = true, .cuda_cards = 1, .mtp = false, .architecture = "qwen35moe"};
    EXPECT_EQ(gpuServingRefusal(good), "");
    const auto refused = [&](auto change, const std::string &why) { auto f = good; change(f); EXPECT_NE(gpuServingRefusal(f).find(why), std::string::npos) << gpuServingRefusal(f); };
    refused([](auto &f) { f.serving = false; }, "drives the runner");
    refused([](auto &f) { f.cuda_cards = 0; }, "CUDA devices");
    refused([](auto &f) { f.cuda_cards = 2; }, "several GPUs");
    refused([](auto &f) { f.mtp = true; f.architecture = "qwen3"; }, "--mtp");
    auto drafts = good;
    drafts.mtp = true;
    EXPECT_EQ(gpuServingRefusal(drafts), "") << "this predictor has serving bodies";
    const GPUServingFacts qwen4{.serving = true, .cuda_cards = 1, .mtp = false, .architecture = "qwen4exp"};
    EXPECT_EQ(gpuServingRefusal(qwen4), "");
    auto qwen4_mtp = qwen4;
    qwen4_mtp.mtp = true;
    EXPECT_EQ(gpuServingRefusal(qwen4_mtp), "") << "qwen4exp predictor has serving bodies";
    const GPUServingFacts dsv4_one{.serving = true, .cuda_cards = 1, .architecture = "deepseek4"};
    EXPECT_EQ(gpuServingRefusal(dsv4_one), "") << "single-GPU DeepSeek-V4 has exact serving bodies";
    auto dsv4_one_drafter = dsv4_one;
    dsv4_one_drafter.drafter = true;
    EXPECT_NE(gpuServingRefusal(dsv4_one_drafter).find("--no-mtp"), std::string::npos);
    dsv4_one_drafter.block_drafter = true;
    EXPECT_EQ(gpuServingRefusal(dsv4_one_drafter), "") << "single-GPU DeepSeek-V4 block drafter has serving bodies";
    const GPUServingFacts cards{.serving = true, .cuda_cards = 2, .architecture = "deepseek4"};
    EXPECT_EQ(gpuServingRefusal(cards), "");
    auto drafter = cards;
    drafter.drafter = true;
    EXPECT_NE(gpuServingRefusal(drafter).find("--no-mtp"), std::string::npos);
    drafter.block_drafter = true;
    EXPECT_EQ(gpuServingRefusal(drafter), "") << "the block drafter has serving bodies";
}

TEST(Test__GPUServingPages, NonPowerOfTwoGPUPageTokensAreRefused)
{
    const GPUServingAttention attn{.family = KVCacheFamily::Hybrid, .format = KVStorageFormat::FP16,
        .layers = 2, .query_heads = 8, .kv_heads = 2, .head_dim = 64};
    DeepSeekV4MemoryGeometry model;
    model.window = 128; model.head_dim = 512; model.rope_dim = 64; model.index_head_dim = 128;
    model.compress_ratios = {0, 4}; model.layers = 2;
    const auto state = model.servingState();

    for (const int bad : {0, 8, 24, 48, 96, 192})
    {
        try
        {
            (void)GPUServingPages::of(attn, bad, DeviceId::cuda(0));
            FAIL() << "Expected GPUServingPages::of(attention) to reject page_tokens=" << bad;
        }
        catch (const std::invalid_argument &error)
        {
            EXPECT_NE(std::string(error.what()).find("power of two"), std::string::npos) << error.what();
        }
        try
        {
            (void)GPUServingPages::of(state, bad, DeviceId::cuda(0));
            FAIL() << "Expected GPUServingPages::of(state) to reject page_tokens=" << bad;
        }
        catch (const std::invalid_argument &error)
        {
            EXPECT_NE(std::string(error.what()).find("power of two"), std::string::npos) << error.what();
        }
        GPUServingGeometry g;
        g.seats = 2; g.context = 512; g.page_rows = static_cast<std::uint32_t>(bad);
        g.most_chunk_rows = 512; g.most_body_rows = 16; g.most_steps = 8; g.vocabulary = 1000;
        g.cards = 1; g.frames = 32; g.pages.frame_bytes = 4096; g.pages.sections = {{0, 0, 64, 1}};
        EXPECT_NE(g.refusal().find("power of two"), std::string::npos) << "page_rows=" << bad << " refusal=" << g.refusal();
    }
}

TEST(Test__GPUServingPages, PagedOnlyGPUArchitecturesRefuseOneAtATimeRingFallback)
{
    const auto qwen4_cuda = oneAtATimeGPUServingRefusal("qwen4exp", true, true, "no serving bodies for several GPUs yet");
    EXPECT_NE(qwen4_cuda.find("Qwen4Exp on CUDA"), std::string::npos) << qwen4_cuda;
    EXPECT_NE(qwen4_cuda.find("no serving bodies for several GPUs yet"), std::string::npos) << qwen4_cuda;
    EXPECT_NE(oneAtATimeGPUServingRefusal("qwen4exp", true, true, "").find("not admitted"), std::string::npos);
    EXPECT_EQ(oneAtATimeGPUServingRefusal("qwen4exp", true, false, "rocm"), "");
    EXPECT_EQ(oneAtATimeGPUServingRefusal("qwen4exp", false, false, "cpu"), "");

    const auto ds4_cuda = oneAtATimeGPUServingRefusal(kDeepSeekV4Architecture, true, true, "no bodies");
    EXPECT_NE(ds4_cuda.find("DeepSeek-V4 on a GPU"), std::string::npos) << ds4_cuda;
    EXPECT_NE(oneAtATimeGPUServingRefusal(kDeepSeekV4Architecture, true, false, "rocm").find("DeepSeek-V4"), std::string::npos);
    EXPECT_EQ(oneAtATimeGPUServingRefusal("qwen35moe", true, true, "reason"), "");
}

TEST(Test__GPUServingPages, ABlockDrafterOnAGPUNeverServesOneAfterTheOther)
{
    EXPECT_EQ(oneAtATimeGPUDrafterRefusal(false, "anything"), "") << "no block drafter, or a CPU: the ring may serve";
    const auto why = oneAtATimeGPUDrafterRefusal(true, "no serving bodies for these weights");
    EXPECT_NE(why.find("paged serving session only"), std::string::npos) << why;
    EXPECT_NE(why.find("no serving bodies for these weights"), std::string::npos) << "the pool's own reason is kept";
    EXPECT_NE(why.find("--no-mtp"), std::string::npos) << "the way out is named";
    EXPECT_NE(oneAtATimeGPUDrafterRefusal(true, "").find("not admitted"), std::string::npos);
}

TEST(Test__GPUServingPages, BlockDrafterGeometryHasKeptRowsAndNoTracedStates)
{
    GPUServingGeometry g;
    g.seats = 4; g.context = 4000; g.page_rows = 64; g.most_chunk_rows = 512; g.most_body_rows = 12;
    g.counted_pieces = 64; g.most_steps = 8; g.vocabulary = 1000; g.cards = 2;
    g.most_drafts = 5; g.block_drafts = 5;
    g.state_bytes = 1u << 20; g.state_spans = 4;
    g.pages.frame_bytes = 4096;
    g.pages.sections = {{0, 0, 64, 1}};
    ASSERT_TRUE(g.fit(std::size_t(1) << 34, 500));
    EXPECT_EQ(g.refusal(), "");
    EXPECT_EQ(g.bodyLimits().block_drafts, 5u);
    EXPECT_EQ(llaminar2::serving_step::mostDrafting(g.bodyLimits()), 1u);
    const auto bytesOf = [&](const char *name) -> std::size_t {
        const auto all = g.arrays();
        const auto it = std::find_if(all.begin(), all.end(), [&](const auto &a) { return std::string_view(a.name) == name; });
        return it == all.end() ? 0u : it->bytes;
    };
    EXPECT_GT(bytesOf("kept_count"), 0u);
    EXPECT_GT(bytesOf("kept_positions"), 0u);
    EXPECT_GT(bytesOf("kept_seats"), 0u);
    EXPECT_EQ(bytesOf("traced_states"), 0u);
    auto bad = g;
    bad.most_drafts = 0;
    EXPECT_NE(bad.refusal(), "");
}

/** @test Sparse QSA index sections sit beside main layers only, 256B-aligned without overlapping KV or predictor layers. */
TEST(Test__GPUServingPages, SparseIndexSectionsSitBesideMainLayersOnly)
{
    for (const auto format : {KVStorageFormat::FP32, KVStorageFormat::FP16, KVStorageFormat::BF16, KVStorageFormat::Q8_1})
    {
        const GPUServingAttention a{
            .family = KVCacheFamily::Hybrid, .format = format,
            .layers = 5, .query_heads = 24, .kv_heads = 2, .head_dim = 256, .predictor_layers = 1,
            .sparse_index = KVPageSection{.row_bytes = 128u * sizeof(float), .row_tokens = 4u}};
        constexpr int kTokens = 64;
        const auto pages = GPUServingPages::of(a, kTokens, DeviceId::cuda(0));
        ASSERT_EQ(pages.layers.size(), 5u);
        ASSERT_EQ(pages.sections.size(), 9u); // 5 KV sections + 4 main sparse index sections.
        std::uint64_t end = 0;
        for (const auto &s : pages.sections)
        {
            EXPECT_EQ(s.offset % 256, 0u);
            EXPECT_GE(s.offset, end) << "sections overlap";
            end = s.offset + s.lead_bytes + std::uint64_t(kTokens / s.row_tokens) * s.row_bytes;
        }
        EXPECT_LE(end, pages.frame_bytes);
        for (int i = 0; i < 4; ++i)
        {
            const auto &l = pages.layers[i];
            const auto &idx = pages.sections[static_cast<std::size_t>(2 * i + 1)];
            EXPECT_EQ(l.section.index_offset, idx.offset);
            EXPECT_EQ(l.section.index_row_bytes, 512u);
            EXPECT_EQ(l.section.index_row_tokens, 4u);
            EXPECT_EQ(idx.lead_bytes, 0u);
            EXPECT_EQ(idx.row_bytes, 512u);
            EXPECT_EQ(idx.row_tokens, 4u);
            auto sec = l.section;
            auto *const base = reinterpret_cast<std::uint8_t *>(std::uintptr_t(1) << 40);
            const serving_pages::PageEntry entries[2]{
                serving_pages::PageEntry::make(serving_pages::PagePlace::Resident, 3),
                serving_pages::PageEntry::make(serving_pages::PagePlace::Resident, 7)};
            sec.pool = base;
            sec.table = entries;
            sec.frame_bytes = pages.frame_bytes;
            sec.pages_per_request = 2;
            EXPECT_EQ(reinterpret_cast<std::uint8_t *>(sec.indexRowOf(entries[0], 5)) - base,
                      std::ptrdiff_t(3u * pages.frame_bytes + idx.offset + 5u * 512u));
            EXPECT_EQ(reinterpret_cast<std::uint8_t *>(sec.indexRow(0, 16 + 2)) - base,
                      std::ptrdiff_t(7u * pages.frame_bytes + idx.offset + 2u * 512u));
        }
        // Predictor layer has KV storage only, no sparse index.
        EXPECT_EQ(pages.layers[4].section.index_offset, 0u);
        EXPECT_EQ(pages.layers[4].section.index_row_bytes, 0u);
        EXPECT_EQ(pages.layers[4].section.index_row_tokens, 0u);
    }

    // Invalid sparse index or predictor counts are refused.
    GPUServingAttention bad{
        .family = KVCacheFamily::Hybrid, .format = KVStorageFormat::FP16,
        .layers = 2, .query_heads = 24, .kv_heads = 2, .head_dim = 256, .predictor_layers = 2,
        .sparse_index = KVPageSection{.row_bytes = 512u, .row_tokens = 4u}};
    EXPECT_THROW((void)GPUServingPages::of(bad, 64, DeviceId::cuda(0)), std::invalid_argument);
    bad.predictor_layers = -1;
    EXPECT_THROW((void)GPUServingPages::of(bad, 64, DeviceId::cuda(0)), std::invalid_argument);
    bad.predictor_layers = 0;
    bad.sparse_index->row_tokens = 3u; // 64 not divisible by 3
    EXPECT_THROW((void)GPUServingPages::of(bad, 64, DeviceId::cuda(0)), std::invalid_argument);
}

/** @test Sparse QSA + PLE seat state extents and span counts match the bank geometry. */
TEST(Test__GPUServingPages, SparseSeatStateExtentsAndSpans)
{
    GPUServingSparseSeatState empty{};
    EXPECT_FALSE(empty.enabled());
    EXPECT_EQ(empty.seatBytes(), 0u);
    EXPECT_EQ(empty.spanCount(), 0u);
    EXPECT_EQ(GPUServingRecurrentStateBank::sparseBytes(8, empty), 0u);

    GPUServingSparseSeatState qfn{
        .sparse_layers = 12, .pool_size = 4, .index_dim = 128,
        .residual_width = 10240, .ple_conv_history = 9, .ple_token_history = 2, .ple_eos = 248044};
    EXPECT_TRUE(qfn.enabled());
    EXPECT_EQ(qfn.partialKeyFloatsPerLayer(), 512u);
    const std::size_t want_seat = 12u * 512u * sizeof(float) + 2u * sizeof(std::int32_t) + 9u * 10240u * sizeof(float);
    EXPECT_EQ(qfn.seatBytes(), want_seat);
    EXPECT_EQ(qfn.spanCount(), 14u); // 12 QSA layers + 1 PLE tokens + 1 PLE conv.
    EXPECT_GT(GPUServingRecurrentStateBank::sparseBytes(8, qfn), 8u * want_seat);
}
} // namespace
