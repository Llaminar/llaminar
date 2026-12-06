/**
 * @file DeepSeekV4DSparkCUDADraftGraphReplay.inc
 * @brief Replay original committed inputs through the composed native greedy draft graph.
 */
void replayWholeCUDADraft(DeviceGraphOrchestrator &original, BufferArena &arena,
    const std::shared_ptr<const deepseek4::DeepSeekV4DSparkPreparedSidecar> &draft,
    const PreparedGPUContextUsePermit &permit, const std::shared_ptr<PhysicalMemoryAuthority> &memory,
    const SerialWorkspaceFamilyPlan &plan)
{
    using namespace deepseek4;
    using B = BufferId;
    const auto &m = draft->manifest();
    const auto d = draft->device();
    auto *cache = original.inferenceState().kv_cache.get();
    const auto *freeze = original.frozenWeightSet();
    auto *backend = getBackendFor(d);
    const auto &worker = permit.worker();
    auto *stream = worker->defaultStream();
    ASSERT_TRUE(cache && freeze && backend && stream);
    auto ctx = IDeviceContext::create(d, 1);
    ASSERT_TRUE(ctx);
    DeviceWorkspaceManager workspace(d, plan.totalPhysicalBytes(), memory);
    ASSERT_TRUE(workspace.allocateSerialFamily(plan));
    auto graph = DSparkCUDADraftGraph::buildGreedy(draft, *freeze, arena, *cache);
    ASSERT_EQ(graph.getExecutionOrder().size(), 5u + 3u*m.stages());
    for (auto *stage : graph.getExecutionStages())
        if (auto *consumer = dynamic_cast<IWorkspaceConsumer *>(stage)) consumer->bindWorkspace(&workspace);
    DeviceGraphExecutor executor;
    executor.setArena(&arena);
    auto native = worker->createGraphCapture(stream);
    ASSERT_TRUE(native && executor.captureRetainedGraphFragment(graph, ctx.get(), native.get(), "composed CUDA draft graph"));
    ASSERT_TRUE(native->instantiate());
    EXPECT_LE(native->nodeCount(), 32u+8u*m.stages());
    ::testing::Test::RecordProperty("whole_draft_native_nodes", std::to_string(native->nodeCount()));

    const auto dir = std::filesystem::path(std::getenv("LLAMINAR_DSPARK_CONTEXT_REPLAY_DIRECTORY"));
    ASSERT_EQ(sha256FileHex(dir / "context.json"), "39002dc4a011d855655af2efaaf5ae18516acda4ba85a2a7ffae75fb5aa973c2");
    ASSERT_EQ(sha256FileHex(dir / "proposal-cuda-native.json"), "f0a247dc99fee9b6667ef5f277fe3c9826d1d1a0214fa5c8503167c22c2d08a1");
    const auto context = nlohmann::json::parse(std::ifstream(dir / "context.json"));
    const auto proposal = nlohmann::json::parse(std::ifstream(dir / "proposal-cuda-native.json"));
    const auto layout = m.contextLayout();
    const auto rows = static_cast<std::size_t>(m.blockSize());
    std::vector<std::int32_t> tokens(rows), support(rows*3), first;
    std::vector<float> q(rows*3), confidence(rows), firstConfidence;
    const auto upload = [&](B id, const void *src, std::size_t bytes) {
        return backend->hostToDeviceOnStream(arena.getDevicePtr(id, d), src, bytes, d.ordinal, stream) &&
            (arena.markWritten(id, d, stream), true);
    };
    const auto observe = [&](B id, auto &out) {
        return backend->deviceToHostOnStream(out.data(), arena.getDevicePtr(id, d), out.size()*sizeof(out[0]), d.ordinal, stream);
    };
    for (const auto scenario : {0, 1, 0})
    {
        const auto &frame = proposal.at("cases").at(scenario);
        const int frontier = frame.at("frontier");
        const std::int32_t anchor = frame.at("anchor").at("token");
        std::vector<std::uint8_t> ring(layout.ringBytes(), 0xa5), compact, after(ring.size());
        for (std::size_t l = 0; l < m.stages(); ++l)
            for (int p = layout.firstPosition(frontier); p < frontier; ++p)
            {
                const auto hex = context.at("packed").at(l).at(p).get<std::string>();
                ASSERT_EQ(hex.size(), layout.entryBytes()*2u);
                for (std::size_t b = 0; b < layout.entryBytes(); ++b)
                {
                    unsigned value = 0;
                    const auto *start = hex.data() + b*2u;
                    const auto parsed = std::from_chars(start, start+2, value, 16);
                    ASSERT_TRUE(parsed.ec == std::errc{} && parsed.ptr == start+2);
                    ring[layout.offset(l,p)+b] = static_cast<std::uint8_t>(value);
                    compact.push_back(static_cast<std::uint8_t>(value));
                }
            }
        const std::vector<std::int32_t> initSupport(support.size(), -19);
        const std::vector<float> initQ(q.size(), -3.f);
        ASSERT_TRUE(cache->importModelStateFrontier(0, frontier, stream));
        ASSERT_TRUE(upload(B::MTP_CONDITION_TOKEN, &anchor, sizeof(anchor)));
        ASSERT_TRUE(upload(B::DSPARK_RING, ring.data(), ring.size()));
        ASSERT_TRUE(upload(B::DSPARK_SUPPORT, initSupport.data(), initSupport.size()*sizeof(initSupport[0])));
        ASSERT_TRUE(upload(B::DSPARK_PROBABILITY, initQ.data(), initQ.size()*sizeof(initQ[0])));
        ASSERT_TRUE(native->launch());
        ASSERT_TRUE(observe(B::DSPARK_PROPOSALS, tokens) && observe(B::DSPARK_SUPPORT, support) &&
            observe(B::DSPARK_PROBABILITY, q) && observe(B::DSPARK_CONFIDENCE, confidence) && observe(B::DSPARK_RING, after));
        std::int32_t observedFrontier = -1;
        ASSERT_TRUE(backend->deviceToHostOnStream(&observedFrontier, cache->deviceSequenceCachedTokenCountPtr(),
            sizeof(observedFrontier), d.ordinal, stream));
        ASSERT_TRUE(backend->synchronizeStream(stream, d.ordinal));
        EXPECT_EQ(observedFrontier, frontier);
        EXPECT_EQ(after, ring);
        for (std::size_t r = 0; r < rows; ++r)
        {
            EXPECT_GE(tokens[r], 0); EXPECT_LT(tokens[r], m.block().vocab);
            EXPECT_EQ(support[r*3], tokens[r]); EXPECT_EQ(q[r*3], 1.f);
            for (auto i : {1u, 2u}) { EXPECT_EQ(support[r*3+i], -19); EXPECT_EQ(q[r*3+i], -3.f); }
        }
        if (scenario != 0) continue; // Wrapped record uses a different, stochastic law.
        const auto digest = sha256BytesHex({reinterpret_cast<const char *>(compact.data()), compact.size()});
        ASSERT_TRUE(digest);
        const nlohmann::json *expected = nullptr;
        for (const auto &v : frame.at("variants"))
            if (v.at("packed_context_sha256") == *digest) expected = &v;
        ASSERT_TRUE(expected);
        const auto &recorded = expected->at("proposals");
        ASSERT_EQ(recorded.size(), tokens.size());
        auto predecessor = anchor;
        for (std::size_t i = 0; i < tokens.size(); ++i)
        {
            EXPECT_EQ(recorded.at(i).at("predecessor"), predecessor);
            EXPECT_EQ(recorded.at(i).at("position"), frontier + static_cast<int>(i));
            EXPECT_EQ(tokens[i], recorded.at(i).at("token").get<std::int32_t>());
            predecessor = tokens[i];
        }
        const auto ref = expected->at("confidence").get<std::vector<float>>();
        ASSERT_EQ(ref.size(), confidence.size());
        for (std::size_t i = 0; i < ref.size(); ++i)
            EXPECT_LE(std::abs(ref[i]-confidence[i]), 3e-4f+8e-4f*std::abs(ref[i]));
        if (first.empty()) { first = tokens; firstConfidence = confidence; }
        else
        {
            EXPECT_EQ(first, tokens);
            EXPECT_EQ(std::memcmp(firstConfidence.data(), confidence.data(), confidence.size()*sizeof(float)), 0);
        }
    }
}
