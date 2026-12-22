/**
 * @file DeepSeekV4CountedSparseTileReplay.inc
 * @brief Exact sparse tile replay across head, KV, and live-window boundaries.
 */

/** @test The counted tile preserves literal per-head output and immutable KV on retained dirty replays. */
TEST_F(DeepSeekV4CUDAKernels, CountedSparseAttentionTileReplay)
{
    namespace backend = llaminar2::deepseek4::cuda;
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    const auto device = llaminar2::DeviceId::cuda(ordinal);
    llaminar2::initializeCUDAHardwareMetadata();
    struct Shape { int heads; PackedKVEntryFormat kv; };
    constexpr Shape shapes[]{{1, {64, 0}}, {16, {66, 2}}, {17, {126, 62}}, {31, {190, 62}},
        {32, {510, 62}}, {33, {512, 64}}, {65, {512, 448}}};
    // A word-aligned but not doubleword-aligned packed view is legal. The
    // later image replay also rotates both banks across multi-tile packed data.
    constexpr int capacity = 35, window = 23, poolRows = 64, wordGuard = 4, byteGuard = 20;
    constexpr float poison = -797.f;
    constexpr std::int32_t countGuard = 53687;
    const std::vector<std::int32_t> text(capacity, 5);
    auto image = text;
    std::fill(image.begin() + 1, image.end() - 1, 1002);
    image[1] = 1000;
    image[capacity - 2] = 1004;
    for (const auto &[heads, format] : shapes)
    {
        const int dim = format.headDim;
        SCOPED_TRACE(heads);
        SCOPED_TRACE(dim);
        SCOPED_TRACE(format.ropeDim);
        const RopePolicy rope{.ropeDim = format.ropeDim};
        const auto pack = [&](int entries, unsigned seed) {
            auto input = randomVector(static_cast<std::size_t>(entries) * dim, seed, 0.125f);
            std::vector<std::uint8_t> bytes(entries * format.entryBytes() + 2 * byteGuard, 0xD5u);
            for (int r = 0; r < entries; ++r)
                qat::packKVEntry(format, input.data() + r * dim, bytes.data() + byteGuard + r * format.entryBytes());
            return bytes;
        };
        const auto ringSeed = pack(window, 216), poolSeed = pack(poolRows, 217);
        auto kv = randomVector(capacity * dim, 218, 0.25f);
        for (int r = 0; r < capacity; ++r) qat::apply(ActivationQuant::FP8NopeBF16Rope, kv.data() + r * dim, dim, format.ropeDim);
        DeviceBuffer<float> q(capacity * heads * dim), chunk(kv.size()), sinks(heads), out(q.count + 2 * wordGuard);
        DeviceBuffer<std::uint8_t> ring(ringSeed.size()), pool(poolSeed.size());
        DeviceBuffer<std::int32_t> live(3), tokens(capacity), positions(capacity);
        upload(q, randomVector(q.count, 219, 0.3f)); upload(chunk, kv);
        upload(sinks, randomVector(sinks.count, 220, 0.2f));
        upload(ring, ringSeed); upload(pool, poolSeed);
        const auto rows = llaminar2::DeviceRowRange::deviceCounted(capacity, live.data + 1);
        const RowExtent e{capacity, live.data + 1};
        for (const auto access : {CompressedAccess::None, CompressedAccess::All})
        {
            SCOPED_TRACE(static_cast<int>(access));
            const int ratio = access == CompressedAccess::All ? 128 : 0;
            const auto binding = backend::NativeAttentionBinding{rows,
                {.extent = e, .heads = heads, .format = format, .window = window, .ratio = ratio,
                 .access = access, .scale = 1.f / std::sqrt(static_cast<float>(dim)), .rope = rope,
                 .positions = positions.data, .query = q.data, .chunkKV = chunk.data, .rawRing = ring.data + byteGuard,
                 .pool = ratio ? pool.data + byteGuard : nullptr, .sinks = sinks.data, .output = out.data + wordGuard,
                 .tokens = tokens.data, .imageIds = {1000, 5}},
                {e, format, window, positions.data, chunk.data, ring.data + byteGuard}, std::nullopt,
                backend::NativeAttentionPhase::CountedPrefillProjectionOwnsRaw};
            auto foreign = binding;
            ++foreign.raw.ring;
            ++foreign.attention.rawRing;
            EXPECT_THROW(static_cast<void>(backend::NativeAttentionProgram::prepare(device, foreign, 53u)), std::invalid_argument);
            if (ratio)
            {
                foreign = binding;
                ++foreign.attention.pool;
                EXPECT_THROW(static_cast<void>(backend::NativeAttentionProgram::prepare(device, foreign, 53u)), std::invalid_argument);
            }
            const auto program = backend::NativeAttentionProgram::prepare(device, binding, 53u);
            llaminar2::CUDAGraphCapture graph(stream_, ordinal);
            ASSERT_TRUE(graph.beginCapture());
            program.record(stream_, 53u);
            ASSERT_TRUE(graph.endCapture());
            ASSERT_TRUE(graph.instantiate());
            ASSERT_EQ(graph.loweredLiveLaunchSiteCount(), 1u);
            struct Frame { int rows, start; bool hasImage; };
            constexpr Frame frames[]{{35, 1779, true}, {17, 1791, true}, {0, 0, false}, {1, 0, false},
                {35, 1801, false}, {17, 7543, true}, {35, 7549, true}, {35, 1779, true}};
            const std::vector<float> reset(out.count, poison);
            for (const auto [count, start, hasImage] : frames)
            {
                SCOPED_TRACE(count);
                SCOPED_TRACE(start);
                SCOPED_TRACE(hasImage);
                std::vector<std::int32_t> pos(capacity, -1);
                for (int r = 0; r < count; ++r) pos[r] = start + r;
                upload(positions, pos); upload(tokens, hasImage ? image : text);
                upload(live, {countGuard, count, countGuard});
                upload(out, reset);
                if (count)
                {
                    auto a = binding.attention; a.extent = {count, nullptr};
                    gpu_->sparseAttention(a, stream_);
                }
                const auto expected = download(out);
                upload(out, reset);
                ASSERT_TRUE(graph.launch());
                const auto actual = download(out);
                ASSERT_EQ(std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)), 0);
                for (int i = 0; i < wordGuard; ++i) EXPECT_EQ(actual[i], poison);
                const auto liveWords = static_cast<std::size_t>(count) * heads * dim;
                for (std::size_t i = wordGuard + liveWords; i < actual.size(); ++i)
                    ASSERT_EQ(actual[i], poison);
                EXPECT_EQ(download(positions), pos);
                EXPECT_EQ(download(live), (std::vector<std::int32_t>{countGuard, count, countGuard}));
                EXPECT_EQ(download(ring), ringSeed);
                EXPECT_EQ(download(pool), poolSeed);
            }
        }
        EXPECT_EQ(download(chunk), kv);
    }
}
