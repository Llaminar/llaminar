/**
 * @file DeepSeekV4CountedImageAttentionReplay.inc
 * @brief Positive native image-mask replay against a hand-computed sink-attention oracle.
 */

/** @test The retained attention mask admits future image keys but never future text or stale padding. */
TEST_F(DeepSeekV4CUDAKernels, CountedImageAttentionReplay)
{
    namespace backend = llaminar2::deepseek4::cuda;
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    const auto device = llaminar2::DeviceId::cuda(ordinal);
    llaminar2::initializeCUDAHardwareMetadata();
    constexpr int rows = 5, heads = 1, hidden = 128, window = 2;
    constexpr float guard = -99.f;
    const PackedKVEntryFormat format{hidden, 64};
    DeviceBuffer<std::int32_t> live(1), tokens(rows), positions(rows);
    DeviceBuffer<float> q(rows * hidden), kv(q.count), sink(heads), out(q.count);
    DeviceBuffer<std::uint8_t> ring(window * format.entryBytes());
    upload(q, std::vector<float>(q.count, 0.f));
    std::vector<float> values(kv.count, 0.f);
    for (int r = 0; r < rows; ++r) values[r * hidden] = static_cast<float>(1 << r);
    upload(kv, values);
    upload(sink, std::vector<float>{0.f});
    upload(positions, std::vector<std::int32_t>{0, 1, 2, 3, 4});
    const auto count = llaminar2::DeviceRowRange::deviceCounted(rows, live.data);
    const RowExtent e{rows, live.data};
    const auto binding = backend::NativeAttentionBinding{count,
        {.extent = e, .heads = heads, .format = format, .window = window, .ratio = 0,
         .access = CompressedAccess::None, .scale = 1.f, .rope = {.ropeDim = 64}, .positions = positions.data,
         .query = q.data, .chunkKV = kv.data, .rawRing = ring.data, .sinks = sink.data, .output = out.data,
         .tokens = tokens.data, .imageIds = {1000, 5}},
        {e, format, window, positions.data, kv.data, ring.data}, std::nullopt,
        backend::NativeAttentionPhase::CountedPrefill};
    auto program = backend::NativeAttentionProgram::prepare(device, binding, 47u);
    llaminar2::CUDAGraphCapture graph(stream_, ordinal);
    ASSERT_TRUE(graph.beginCapture());
    program.record(stream_, 47u);
    ASSERT_TRUE(graph.endCapture());
    ASSERT_TRUE(graph.instantiate());
    ASSERT_EQ(graph.loweredLiveLaunchSiteCount(), 2u);
    const std::vector<std::int32_t> image{5, 1000, 1002, 1004, 6}, text{5, 8, 9, 10, 6};
    const auto replay = [&](const std::vector<std::int32_t> &ids, std::initializer_list<float> expected) {
        upload(out, std::vector<float>(out.count, guard));
        upload(ring, std::vector<std::uint8_t>(ring.count, 0x37));
        upload(tokens, ids);
        upload(live, std::vector<std::int32_t>{static_cast<std::int32_t>(expected.size())});
        ASSERT_TRUE(graph.launch());
        const auto actual = download(out);
        std::size_t row = 0;
        for (const float v : expected)
        {
            EXPECT_NEAR(actual[row * hidden], v, 2e-6f) << row;
            for (int col = 1; col < hidden; ++col) EXPECT_EQ(actual[row * hidden + col], 0.f);
            ++row;
        }
        for (std::size_t i = row * hidden; i < actual.size(); ++i) EXPECT_EQ(actual[i], guard);
    };
    // q and sink logits are zero: every key contributes equally and the
    // virtual sink contributes one extra denominator term but no value.
    replay(image, {1.f/2, 15.f/5, 14.f/4, 14.f/4, 24.f/3});
    replay(text, {1.f/2, 3.f/3, 6.f/3, 12.f/3, 24.f/3});
    replay(image, {1.f/2, 3.f/3});  // END at index 3 is stale, outside live prefix.
    replay(image, {});
    replay(image, {1.f/2, 15.f/5, 14.f/4, 14.f/4, 24.f/3});
}
