/**
 * @file DeepSeekV4DSparkCUDABlockAttentionReplay.inc
 * @brief Replay recorded tiny draft Q/KV and packed context through the production arena binding.
 *
 * The independent PyTorch partial-window trace is authenticated by its packed
 * input digest. Wrapped replays compare the same-stream native leaf at the
 * explicit original per-layer address; those are binding and replay controls.
 */

/** @brief Replay the three exact stage borrows across different live contexts without recapture. */
void replayCUDADraftBlockAttention(BufferArena &arena,
    const std::shared_ptr<const deepseek4::DeepSeekV4PreparedDrafter> &draft,
    const PreparedGPUContextUsePermit &permit)
{
    using namespace deepseek4;
    using B = BufferId;
    const auto &m = draft->manifest();
    const auto device = draft->device();
    const auto &worker = permit.worker();
    void *const stream = worker->defaultStream();
    auto *backend = getBackendFor(device);
    auto context = IDeviceContext::create(device, 1);
    ASSERT_TRUE(backend && context && stream);
    const auto gpu = [&](B id) { return arena.getDevicePtr(id, device); };
    const auto upload = [&](B id, const auto &v) {
        return backend->hostToDeviceOnStream(gpu(id), v.data(), v.size() * sizeof(v[0]), device.ordinal, stream) &&
            (arena.markWritten(id, device, stream), true);
    };
    const auto read = [&](B id, auto &v) {
        return backend->deviceToHostOnStream(v.data(), gpu(id), v.size() * sizeof(v[0]), device.ordinal, stream);
    };
    const auto dir = std::filesystem::path(std::getenv("LLAMINAR_DSPARK_CONTEXT_REPLAY_DIRECTORY"));
    ASSERT_EQ(sha256FileHex(dir / "context.json"), "39002dc4a011d855655af2efaaf5ae18516acda4ba85a2a7ffae75fb5aa973c2");
    ASSERT_EQ(sha256FileHex(dir / "proposal-cuda-native.json"), "f0a247dc99fee9b6667ef5f277fe3c9826d1d1a0214fa5c8503167c22c2d08a1");
    const auto trace = nlohmann::json::parse(std::ifstream(dir / "context.json"));
    const auto proposals = nlohmann::json::parse(std::ifstream(dir / "proposal-cuda-native.json"));
    ASSERT_EQ(proposals.at("artifact_sha256").at("context.json"), *sha256FileHex(dir / "context.json"));
    ASSERT_EQ(proposals.at("block_rows"), m.blockSize());
    ASSERT_EQ(proposals.at("context_window"), m.window());
    ASSERT_EQ(trace.at("packed").size(), m.stages());
    const auto &cases = proposals.at("cases");
    ASSERT_EQ(cases.size(), 3u);
    const auto layout = m.contextLayout();
    std::vector<std::uint8_t> ring(layout.ringBytes(), 0xa5), seenRing(ring.size());
    std::vector<float> output(static_cast<std::size_t>(m.blockSize()) * m.block().queryWidth), control(output.size());
    std::vector<std::vector<std::vector<float>>> seen(m.stages(), std::vector<std::vector<float>>(cases.size()));

    DeviceGraphExecutor executor;
    executor.setArena(&arena);
    EXPECT_THROW((void)DSparkCUDABlockAttention::makeStage(draft, arena, m.stages()), std::invalid_argument);
    // Each layer has the same transient activation addresses, but a different
    // immutable sink and ring offset. Retained native identity includes both.
    std::vector<ComputeGraph> fragments;
    std::vector<std::unique_ptr<IGPUGraphCapture>> native;
    std::set<std::uint64_t> signatures;
    fragments.reserve(m.stages());
    for (std::size_t l = 0; l < m.stages(); ++l)
    {
        auto stage = DSparkCUDABlockAttention::makeStage(draft, arena, l);
        EXPECT_TRUE(signatures.insert(stage->graphCaptureVariantSignature()).second);
        EXPECT_THROW(stage->prepareGraphLaunch(context.get(), nullptr), std::invalid_argument);
        const auto name = stage->name();
        auto &graph = fragments.emplace_back();
        graph.addNode(name, std::move(stage), device);
        graph.setTerminalNode(name);
        auto capture = worker->createGraphCapture(stream);
        ASSERT_TRUE(capture && executor.captureRetainedGraphFragment(graph, context.get(), capture.get(), "draft attention layer ring"));
        ASSERT_TRUE(capture->instantiate());
        EXPECT_EQ(capture->nodeCount(), 1u);
        native.push_back(std::move(capture));
    }

    const auto scale = 1.f / std::sqrt(static_cast<float>(m.kvFormat().headDim));
    for (const auto scenario : {1u, 0u, 2u, 0u, 1u})
    {
        const auto &record = cases.at(scenario);
        const int frontier = record.at("frontier");
        SCOPED_TRACE(frontier);
        const auto first = layout.firstPosition(frontier);
        std::fill(ring.begin(), ring.end(), 0xa5);
        std::vector<std::uint8_t> compact;
        for (std::size_t l = 0; l < m.stages(); ++l)
            for (int p = first; p < frontier; ++p)
            {
                const auto hex = trace.at("packed").at(l).at(p).get<std::string>();
                ASSERT_EQ(hex.size(), layout.entryBytes() * 2u);
                for (std::size_t b = 0; b < layout.entryBytes(); ++b)
                {
                    unsigned value = 0;
                    const auto *const start = hex.data() + b * 2u;
                    const auto parsed = std::from_chars(start, start + 2, value, 16);
                    ASSERT_TRUE(parsed.ec == std::errc{} && parsed.ptr == start + 2);
                    ring[layout.offset(l, p) + b] = static_cast<std::uint8_t>(value);
                    compact.push_back(static_cast<std::uint8_t>(value));
                }
            }
        const auto &variants = record.at("variants");
        const nlohmann::json *chosen = nullptr;
        if (frontier < layout.window())
        {
            const auto digest = sha256BytesHex({reinterpret_cast<const char *>(compact.data()), compact.size()});
            ASSERT_TRUE(digest);
            for (const auto &variant : variants)
                if (variant.at("packed_context_sha256") == *digest) chosen = &variant;
            ASSERT_TRUE(chosen) << "no recorded attention variant for these exact packed bytes";
        }
        else
        {
            ASSERT_EQ(variants.size(), 1u);
            chosen = &variants.at(0);
        }
        const auto &observed = chosen->at("observed");
        const auto positions = observed.at("block_positions").at("values").get<std::vector<std::int32_t>>();
        ASSERT_EQ(positions.size(), static_cast<std::size_t>(m.blockSize()));
        for (int r = 0; r < m.blockSize(); ++r) ASSERT_EQ(positions[r], frontier + r);
        ASSERT_TRUE(upload(deepseek4::DSPARK_RING, ring));
        ASSERT_TRUE(upload(deepseek4::DSPARK_POSITIONS, positions));
        for (std::size_t l = 0; l < m.stages(); ++l)
        {
            SCOPED_TRACE(l);
            const auto prefix = "draft" + std::to_string(l);
            const auto q = observed.at(prefix + "_query").at("values").get<std::vector<float>>();
            const auto kv = observed.at(prefix + "_block_kv").at("values").get<std::vector<float>>();
            ASSERT_EQ(q.size(), output.size());
            ASSERT_EQ(kv.size(), static_cast<std::size_t>(m.blockSize()) * m.kvFormat().headDim);
            ASSERT_TRUE(upload(deepseek4::DSPARK_QUERY, q) && upload(deepseek4::DSPARK_KV, kv));
            ASSERT_TRUE(native[l]->launch());
            ASSERT_TRUE(read(deepseek4::DSPARK_ATTN, output));
            const auto *sinks = draft->stage(l, DrafterStageWeight::AttentionSinks).tensor;
            ASSERT_TRUE(sinks);
            runCUDADeepSeekV4DSparkBlockAttention({.blockRows = m.blockSize(), .heads = m.block().heads, .format = m.kvFormat(),
                .window = m.window(), .scale = scale, .rope = m.rope(), .positions = static_cast<const std::int32_t *>(gpu(deepseek4::DSPARK_POSITIONS)),
                .query = static_cast<const float *>(gpu(deepseek4::DSPARK_QUERY)), .blockKV = static_cast<const float *>(gpu(deepseek4::DSPARK_KV)),
                .ring = static_cast<const std::uint8_t *>(gpu(deepseek4::DSPARK_RING)) + layout.stageBytes() * l,
                .sinks = static_cast<const float *>(sinks->gpu_data_ptr()), .output = static_cast<float *>(gpu(deepseek4::DSPARK_ATTN))}, stream);
            ASSERT_TRUE(read(deepseek4::DSPARK_ATTN, control));
            ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));
            EXPECT_EQ(std::memcmp(output.data(), control.data(), output.size() * sizeof(float)), 0);
            auto &same = seen[l][scenario];
            if (same.empty()) same = output;
            else EXPECT_EQ(std::memcmp(output.data(), same.data(), output.size() * sizeof(float)), 0);
            if (frontier < layout.window())
            {
                const auto expected = observed.at(prefix + "_attn_core").at("values").get<std::vector<float>>();
                ASSERT_EQ(expected.size(), output.size());
                float worst = 0.f;
                for (std::size_t i = 0; i < output.size(); ++i)
                {
                    ASSERT_TRUE(std::isfinite(output[i]) && std::isfinite(expected[i]));
                    worst = std::max(worst, std::abs(output[i] - expected[i]) / (3e-4f + 8e-4f * std::abs(expected[i])));
                }
                EXPECT_LE(worst, 1.f) << "independent partial-window trace";
            }
        }
        ASSERT_TRUE(read(deepseek4::DSPARK_RING, seenRing));
        ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));
        EXPECT_TRUE(seenRing == ring) << "packed context is a read-only input";
    }
}
