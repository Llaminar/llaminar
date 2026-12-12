/** @file DeepSeekV4PrefillInlinePostReplay.inc @brief Host oracle and retained scored top-six comparison. */

TEST(DeepSeekV4SharedDispatch, OnlyHotBF16TripletPairs)
{
    EXPECT_TRUE(llaminar2::test::checkPairedSharedDispatch());
}

/** @test Paired-panel production shared waves against the original fixed-K schedule. */
TEST_F(DeepSeekV4CUDAKernels, CountedPairedSharedReplay)
{
#if CUDART_VERSION >= 13000
    using namespace llaminar2::test;
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    cudaDeviceProp hardware{};
    CUDA_OK(cudaGetDeviceProperties(&hardware, ordinal));
    if (hardware.major != 9 || hardware.minor != 0) GTEST_SKIP() << "Counted paired shared requires Hopper";
    constexpr unsigned capacity = 79, hidden = 4096, middle = 1024;
    DeviceBuffer<float> input(capacity * hidden);
    DeviceBuffer<std::uint16_t> gateWeight(hidden * middle), upWeight(hidden * middle), downWeight(hidden * middle);
    DeviceBuffer<float> ag(capacity * middle), au(ag.count), ad(capacity * hidden), bg(ag.count), bu(au.count), bd(ad.count);
    DeviceBuffer<unsigned> live(1);
    upload(input, randomVector(input.count, 7601, 0.125f));
    const auto weight = [](unsigned count, unsigned seed) {
        std::vector<std::uint16_t> out(count);
        std::uint32_t x = seed;
        for (auto &v : out)
        {
            x = x * 1664525u + 1013904223u;
            v = static_cast<std::uint16_t>(0x3c80u | ((x >> 16u) & 0x807fu));
        }
        return out;
    };
    upload(gateWeight, weight(gateWeight.count, 1));
    upload(upWeight, weight(upWeight.count, 2));
    upload(downWeight, weight(downWeight.count, 3));
    llaminar2::CUDAGraphCapture graph(stream_, ordinal);
    ASSERT_TRUE(graph.beginCapture());
    CUDA_OK(recordPairedSharedReplay(stream_, {input.data, gateWeight.data, upWeight.data, downWeight.data,
        ag.data, au.data, ad.data, live.data, capacity}, false));
    CUDA_OK(recordPairedSharedReplay(stream_, {input.data, gateWeight.data, upWeight.data, downWeight.data,
        bg.data, bu.data, bd.data, live.data, capacity}, true));
    ASSERT_TRUE(graph.endCapture());
    ASSERT_TRUE(graph.instantiate());
    ASSERT_EQ(graph.loweredLiveLaunchSiteCount(), 2u);
    const std::array originals{&ag, &au, &ad}, paired{&bg, &bu, &bd};
    const std::array widths{middle, middle, hidden};
    std::array<std::vector<float>, 3> full;
    for (const unsigned rows : {capacity, 33u, 0u, 1u, capacity})
    {
        const float poison = -7000.0f - float(rows);
        SCOPED_TRACE(rows);
        for (unsigned i = 0; i < widths.size(); ++i)
        {
            upload(*originals[i], std::vector<float>(originals[i]->count, poison));
            upload(*paired[i], std::vector<float>(paired[i]->count, poison));
        }
        upload(live, std::vector{rows});
        ASSERT_TRUE(graph.launch());
        for (unsigned i = 0; i < widths.size(); ++i)
        {
            const auto a = download(*originals[i]), b = download(*paired[i]);
            const auto used = rows * widths[i];
            ASSERT_EQ(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)), 0);
            EXPECT_TRUE(std::all_of(b.begin() + used, b.end(), [&](float v) { return v == poison; }));
            EXPECT_TRUE(std::all_of(b.begin(), b.begin() + used, [&](float v) { return std::isfinite(v) && v != poison; }));
            if (rows == capacity && full[i].empty()) full[i] = b;
            else if (rows == capacity) EXPECT_EQ(std::memcmp(full[i].data(), b.data(), b.size() * sizeof(float)), 0);
        }
    }
#else
    GTEST_SKIP() << "Counted paired shared replay requires CUDA 13 device-updatable work nodes";
#endif
}

/** @test Rounded router plane, independent whole-K oracle and original scored route control across dirty replays. */
TEST_F(DeepSeekV4CUDAKernels, CountedInlinePostReplay)
{
#if CUDART_VERSION >= 13000
    using namespace llaminar2::test;
    using llaminar2::deepseek4::prefillPostRoundedStride;
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    constexpr unsigned capacity = 79, experts = 81, top = 6;
    constexpr float guard = -7306.75f;
    const auto encode = [](float x) {
        const auto bits = std::bit_cast<std::uint32_t>(x);
        return static_cast<std::uint16_t>((bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u);
    };
    const auto decode = [](std::uint16_t v) { return std::bit_cast<float>(std::uint32_t(v) << 16u); };
    const auto dot = [&](const float *a, const std::uint16_t *b, unsigned k) {
        float c = 0.f;
        for (unsigned i = 0; i < k; ++i) c = std::fma(decode(encode(a[i])), decode(b[i]), c);
        return c;
    };
    const auto asWeight = [&](unsigned words, unsigned seed) {
        auto x = randomVector(words, seed, 0.25f);
        std::vector<std::uint16_t> result(words);
        std::transform(x.begin(), x.end(), result.begin(), encode);
        return result;
    };
    // K=79 uses the guarded scalar path; K=96 uses aligned 16-byte slabs.
    for (unsigned k : {79u, 96u})
    {
        SCOPED_TRACE(k);
        DeviceBuffer<float> hidden(capacity * k), biases(experts);
        DeviceBuffer<std::uint16_t> router(experts * k);
        DeviceBuffer<unsigned> live(1), issued(1), issuedOriginal(1);
        DeviceBuffer<float> raw(capacity * experts), rawOriginal(raw.count), scores(raw.count), scoresOriginal(raw.count),
            ids(capacity * top), idsOriginal(ids.count), weights(ids.count), weightsOriginal(ids.count);
        const auto pitch = prefillPostRoundedStride(k);
        DeviceBuffer<std::uint16_t> plane(capacity * pitch);
        auto input = randomVector(hidden.count, 7164, 0.33f);
        auto wr = asWeight(router.count, 7165);
        // Force one tested membership change at the cutoff. The baseline
        // chooses expert 1; round-to-even ties it with expert 0 in A1.
        std::fill_n(input.begin(), k, 0.f);
        input[0] = 1.f + 0x1p-8f;
        input[1] = 1.f;
        for (unsigned e = 0; e < experts; ++e) std::fill_n(wr.begin() + e * k, 2u, std::uint16_t{});
        wr[1] = wr[k] = encode(1.f);
        for (unsigned e = 2; e < 7; ++e) wr[e * k + 1] = encode(float(e));
        upload(hidden, input); upload(biases, std::vector<float>(experts, 0.f));
        upload(router, wr);
        llaminar2::CUDAGraphCapture graph(stream_, ordinal);
        ASSERT_TRUE(graph.beginCapture());
        CUDA_OK(recordInlinePostReplay(stream_, {hidden.data, biases.data, router.data,
            raw.data, scores.data, ids.data, weights.data, live.data, issued.data, capacity, k, experts, plane.data},
            InlinePostReplayMember::RoundedRouter));
        CUDA_OK(recordInlinePostReplay(stream_, {hidden.data, biases.data, router.data,
            rawOriginal.data, scoresOriginal.data, idsOriginal.data, weightsOriginal.data,
            live.data, issuedOriginal.data, capacity, k, experts}, InlinePostReplayMember::OriginalRouter));
        ASSERT_TRUE(graph.endCapture());
        ASSERT_TRUE(graph.instantiate());
        EXPECT_EQ(graph.loweredLiveLaunchSiteCount(), 2u);
        const std::array groups{&raw, &rawOriginal, &scores, &scoresOriginal, &ids, &idsOriginal,
            &weights, &weightsOriginal};
        const std::array strides{experts, experts, experts, experts, top, top, top, top};
        std::array<std::vector<float>, groups.size()> full;
        bool first = true;
        for (const unsigned rows : {capacity, 33u, 0u, 1u, capacity})
        {
            SCOPED_TRACE(rows);
            const float poison = first ? guard : guard - 1.f;
            for (auto *b : groups) upload(*b, std::vector<float>(b->count, poison));
            const std::uint16_t planePoison = first ? 0x7fa7u : 0x5a6cu;
            upload(plane, std::vector<std::uint16_t>(plane.count, planePoison));
            upload(live, std::vector{rows}); upload(issued, std::vector{0u}); upload(issuedOriginal, std::vector{0u});
            ASSERT_TRUE(graph.launch());
            EXPECT_EQ(download(issued)[0], std::min(3u, ((rows + 31) / 32) * ((experts + 63) / 64)));
            EXPECT_EQ(download(issuedOriginal)[0], std::min(3u, ((rows + 7) / 8) * ((experts + 7) / 8)));
            std::array<std::vector<float>, groups.size()> out;
            for (std::size_t n = 0; n < groups.size(); ++n)
            {
                out[n] = download(*groups[n]);
                const auto words = rows * strides[n];
                EXPECT_TRUE(std::all_of(out[n].begin() + words, out[n].end(), [&](float v) { return v == poison; }));
                if (first) full[n] = out[n];
                else EXPECT_EQ(std::memcmp(out[n].data(), full[n].data(), words * sizeof(float)), 0) << n;
            }
            const auto held = download(plane);
            EXPECT_TRUE(std::all_of(held.begin() + rows * pitch, held.end(), [&](auto v) { return v == planePoison; }));
            for (unsigned r = 0; r < rows; ++r)
                for (std::size_t c = 0; c < pitch; ++c)
                    EXPECT_EQ(held[r * pitch + c], c < k ? encode(input[r * k + c]) :
                        (c == k && k % 2u != 0u ? std::uint16_t{0} : planePoison));
            if (!rows) continue;
            struct Error {
                double squared = 0., signal = 0.;
                void add(float actual, float reference)
                {
                    EXPECT_TRUE(std::isfinite(actual));
                    const double e = double(actual) - reference;
                    squared += e * e;
                    signal += double(reference) * reference;
                }
            } routerError;
            for (unsigned r = 0; r < rows; ++r)
            {
                const auto *a = input.data() + r * k;
                for (unsigned e = 0; e < experts; ++e) routerError.add(out[0][r * experts + e], dot(a, wr.data() + e * k, k));
            }
            ASSERT_GT(routerError.signal, 0.);
            EXPECT_LT(std::sqrt(routerError.squared / routerError.signal), 1.e-4);
            EXPECT_EQ(out[0][0], 1.f);
            EXPECT_EQ(out[0][1], 1.f);
            EXPECT_GT(out[1][1], out[1][0]);
            unsigned changedRows = 0, changedSets = 0, changedSlots = 0;
            for (unsigned r = 0; r < rows; ++r)
            {
                std::array<float, top> a{}, b{};
                for (unsigned j = 0; j < top; ++j)
                {
                    a[j] = out[4][r * top + j]; b[j] = out[5][r * top + j];
                    EXPECT_TRUE(a[j] >= 0.f && a[j] < experts && std::floor(a[j]) == a[j]);
                    EXPECT_TRUE(b[j] >= 0.f && b[j] < experts && std::floor(b[j]) == b[j]);
                    changedSlots += a[j] != b[j];
                }
                changedRows += a != b;
                std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end());
                EXPECT_EQ(std::adjacent_find(a.begin(), a.end()), a.end());
                EXPECT_EQ(std::adjacent_find(b.begin(), b.end()), b.end());
                changedSets += a != b;
                if (r == 0)
                {
                    EXPECT_EQ(a, (std::array<float, top>{0, 2, 3, 4, 5, 6}));
                    EXPECT_EQ(b, (std::array<float, top>{1, 2, 3, 4, 5, 6}));
                }
            }
            EXPECT_GT(changedSets, 0u);
            if (first) std::printf("DSV4_INLINE_POST_TOP6 K=%u rows=%u ordered_rows=%u set_rows=%u slots=%u total_slots=%u\n",
                k, rows, changedRows, changedSets, changedSlots, rows * top);
            first = false;
        }
    }
#else
    GTEST_SKIP() << "Counted inline post replay requires CUDA 13 device-updatable work nodes";
#endif
}
