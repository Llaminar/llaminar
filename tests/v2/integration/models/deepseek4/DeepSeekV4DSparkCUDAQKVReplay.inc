/**
 * @file DeepSeekV4DSparkCUDAQKVReplay.inc
 * @brief Replay original fixed draft Q/KV inputs and compare to their independent numeric trace.
 */

/** @brief Exercise actual prepared matrices, the serial native K32 bank and repeated owner replay. */
void replayCUDADraftQKVWave(BufferArena &arena,
    const std::shared_ptr<const deepseek4::DeepSeekV4PreparedDrafter> &draft,
    const PreparedGPUContextUsePermit &permit, const std::shared_ptr<PhysicalMemoryAuthority> &memory,
    const SerialWorkspaceFamilyPlan &plan, bool includePost = false)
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
    constexpr auto fresh = PhysicalMemoryMaterializationKind::NewAllocation;
    constexpr auto owner = PhysicalMemoryOwner::ExecutionWorkspace;
    const auto before = memory->claimedBytes(device, owner, fresh);
    DeviceWorkspaceManager workspace(device, plan.totalPhysicalBytes(), memory);
    ASSERT_TRUE(workspace.allocateSerialFamily(plan));
    EXPECT_EQ(memory->claimedBytes(device, owner, fresh) - before, plan.totalPhysicalBytes());
    const auto gpu = [&](B id) { return arena.getDevicePtr(id, device); };
    const auto upload = [&](B id, const auto &v) {
        return backend->hostToDeviceOnStream(gpu(id), v.data(), v.size() * sizeof(v[0]), device.ordinal, stream) &&
            (arena.markWritten(id, device, stream), true);
    };
    const auto dir = std::filesystem::path(std::getenv("LLAMINAR_DSPARK_CONTEXT_REPLAY_DIRECTORY"));
    ASSERT_EQ(sha256FileHex(dir / "proposal-cuda-native.json"), "f0a247dc99fee9b6667ef5f277fe3c9826d1d1a0214fa5c8503167c22c2d08a1");
    const auto trace = nlohmann::json::parse(std::ifstream(dir / "proposal-cuda-native.json"));
    ASSERT_EQ(trace.at("schema"), "llaminar.deepseek4.dspark.proposal.v3");
    ASSERT_EQ(trace.at("block_rows"), m.blockSize());
    const auto &cases = trace.at("cases");
    ASSERT_EQ(cases.size(), 3u);
    DeviceGraphExecutor executor;
    executor.setArena(&arena);
    EXPECT_THROW((void)DSparkCUDAQKVWave::makeStage(draft, arena, m.stages()), std::invalid_argument);
    std::vector<ComputeGraph> fragments;
    std::vector<std::unique_ptr<IGPUGraphCapture>> native;
    for (std::size_t l = 0; l < m.stages(); ++l)
    {
        auto stage = DSparkCUDAQKVWave::makeStage(draft, arena, l);
        dynamic_cast<IWorkspaceConsumer &>(*stage).bindWorkspace(&workspace);
        EXPECT_THROW(stage->prepareGraphLaunch(context.get(), nullptr), std::invalid_argument);
        const auto name = stage->name();
        auto &graph = fragments.emplace_back();
        graph.addNode(name, std::move(stage), device);
        graph.setTerminalNode(name);
        auto capture = worker->createGraphCapture(stream);
        ASSERT_TRUE(capture && executor.captureRetainedGraphFragment(graph, context.get(), capture.get(), "draft resident Q/KV wave"));
        ASSERT_TRUE(capture->instantiate());
        EXPECT_EQ(capture->nodeCount(), 1u);
        const auto *cudaCapture = dynamic_cast<const CUDAGraphCapture *>(capture.get());
        ASSERT_TRUE(cudaCapture && cudaCapture->graph());
        cudaGraphNode_t node{};
        std::size_t count = 1;
        ASSERT_EQ(cudaGraphGetNodes(cudaCapture->graph(), &node, &count), cudaSuccess);
        ASSERT_EQ(count, 1u);
        cudaKernelNodeParams params{};
        ASSERT_EQ(cudaGraphKernelNodeGetParams(node, &params), cudaSuccess);
        EXPECT_EQ(params.blockDim.x, 256u);
        EXPECT_GT(params.gridDim.x, 0u);
        cudaFuncAttributes attrs{};
        ASSERT_EQ(cudaFuncGetAttributes(&attrs, params.func), cudaSuccess);
        EXPECT_EQ(attrs.localSizeBytes, 0u);
        ::testing::Test::RecordProperty("qkv_layer_" + std::to_string(l) + "_cta", std::to_string(params.gridDim.x));
        ::testing::Test::RecordProperty("qkv_layer_" + std::to_string(l) + "_registers", std::to_string(attrs.numRegs));
        native.push_back(std::move(capture));
    }

    std::vector<ComputeGraph> postFragments;
    std::vector<std::unique_ptr<IGPUGraphCapture>> post;
    if (includePost)
        for (std::size_t l = 0; l < m.stages(); ++l)
        {
            auto stage = DSparkCUDADraftPost::makeStage(draft, arena, l);
            dynamic_cast<IWorkspaceConsumer &>(*stage).bindWorkspace(&workspace);
            EXPECT_THROW(stage->prepareGraphLaunch(context.get(), nullptr), std::invalid_argument);
            const auto name = stage->name();
            auto &graph = postFragments.emplace_back();
            graph.addNode(name, std::move(stage), device);
            graph.setTerminalNode(name);
            auto capture = worker->createGraphCapture(stream);
            ASSERT_TRUE(capture && executor.captureRetainedGraphFragment(graph, context.get(), capture.get(), "original draft post"));
            ASSERT_TRUE(capture->instantiate());
            EXPECT_EQ(capture->nodeCount(), 1u);
            const auto *cudaCapture = dynamic_cast<const CUDAGraphCapture *>(capture.get());
            ASSERT_TRUE(cudaCapture && cudaCapture->graph());
            cudaGraphNode_t node{};
            std::size_t count = 1u;
            ASSERT_EQ(cudaGraphGetNodes(cudaCapture->graph(), &node, &count), cudaSuccess);
            ASSERT_EQ(count, 1u);
            cudaKernelNodeParams params{};
            ASSERT_EQ(cudaGraphKernelNodeGetParams(node, &params), cudaSuccess);
            EXPECT_EQ(params.blockDim.x, 256u);
            EXPECT_GT(params.gridDim.x, 0u);
            post.push_back(std::move(capture));
        }
    constexpr std::array postObservations{
        std::pair{deepseek4::DSPARK_OUT_RANK, "_attn_low_rank"}, std::pair{deepseek4::DSPARK_OUT, "_attn_out"},
        std::pair{deepseek4::DSPARK_NORMALIZED, "_ffn_norm"}, std::pair{deepseek4::DSPARK_ROUTE_IDS, "_router_ids"},
        std::pair{deepseek4::DSPARK_ROUTE_WEIGHTS, "_router_weights"}, std::pair{deepseek4::DSPARK_ROUTED, "_moe_routed"},
        std::pair{deepseek4::DSPARK_SHARED, "_moe_shared"}, std::pair{deepseek4::DSPARK_TRUNK, "_layer_out"}};
    std::vector<std::array<std::vector<float>, postObservations.size()>> firstPost(m.stages());
    const std::array<std::pair<B, const char *>, 3> observations{{
        {deepseek4::DSPARK_NORMALIZED, "_attn_norm"}, {deepseek4::DSPARK_QUERY, "_query"}, {deepseek4::DSPARK_KV, "_block_kv"}}};
    std::vector<std::array<std::vector<float>, 3>> first(m.stages());
    for (const auto scenario : {1u, 2u, 1u})
    {
        const auto &receipt = cases.at(scenario);
        const auto &variants = receipt.at("variants");
        ASSERT_EQ(variants.size(), 1u);
        const auto &o = variants.at(0).at("observed");
        const auto pos = o.at("block_positions").at("values").get<std::vector<std::int32_t>>();
        ASSERT_EQ(pos.size(), static_cast<std::size_t>(m.blockSize()));
        ASSERT_TRUE(upload(deepseek4::DSPARK_POSITIONS, pos));
        for (std::size_t l = 0; l < m.stages(); ++l)
        {
            SCOPED_TRACE(::testing::Message() << "scenario " << scenario << " layer " << l);
            const auto prior = l ? "draft" + std::to_string(l - 1u) + "_layer_out" : "embedding_trunk";
            const auto trunk = o.at(prior).at("values").get<std::vector<float>>();
            ASSERT_EQ(trunk.size(), static_cast<std::size_t>(m.blockSize()) * m.block().hcWidth);
            ASSERT_TRUE(upload(deepseek4::DSPARK_TRUNK, trunk));
            ASSERT_TRUE(native[l]->launch());
            for (std::size_t n = 0; n < observations.size(); ++n)
            {
                const auto &[id, suffix] = observations[n];
                const auto &ref = o.at("draft" + std::to_string(l) + suffix);
                const auto expected = ref.at("values").get<std::vector<float>>();
                ASSERT_EQ(arena.getTensor(id)->size_bytes(), expected.size() * sizeof(float));
                std::vector<float> output(expected.size());
                ASSERT_TRUE(backend->deviceToHostOnStream(output.data(), gpu(id), output.size() * sizeof(float), device.ordinal, stream));
                ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));
                float worst = 0.f;
                const auto error = [](float got, float expected) {
                    return std::abs(got - expected) / (3e-4f + 8e-4f * std::abs(expected));
                };
                for (std::size_t i = 0; i < output.size(); ++i)
                {
                    ASSERT_TRUE(std::isfinite(output[i]) && std::isfinite(expected[i]));
                    auto e = error(output[i], expected[i]);
                    if (e > 1.f && ref.contains("rounding_neighbors"))
                        for (const auto &neighbor : ref.at("rounding_neighbors"))
                            if (neighbor.at(0) == i) e = std::min(e, error(output[i], neighbor.at(1).get<float>()));
                    worst = std::max(worst, e);
                }
                EXPECT_LE(worst, 1.f) << suffix;
                if (scenario == 1)
                {
                    auto &previous = first[l][n];
                    if (previous.empty()) previous = output;
                    else EXPECT_EQ(std::memcmp(previous.data(), output.data(), output.size() * sizeof(float)), 0) << suffix;
                }
            }
            if (!includePost) continue;
            const auto key = "draft" + std::to_string(l);
            const auto attended = o.at(key + "_attn_core").at("values").get<std::vector<float>>();
            ASSERT_EQ(arena.getTensor(deepseek4::DSPARK_ATTN)->size_bytes(), attended.size() * sizeof(float));
            ASSERT_TRUE(upload(deepseek4::DSPARK_ATTN, attended));
            ASSERT_TRUE(post[l]->launch());
            for (std::size_t n = 0; n < postObservations.size(); ++n)
            {
                const auto &[id, suffix] = postObservations[n];
                const auto expected = o.at(key + suffix).at("values").get<std::vector<float>>();
                ASSERT_EQ(arena.getTensor(id)->size_bytes(), expected.size() * sizeof(float));
                std::vector<float> output(expected.size());
                ASSERT_TRUE(backend->deviceToHostOnStream(output.data(), gpu(id), output.size()*sizeof(float), device.ordinal, stream));
                ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));
                for (std::size_t i = 0; i < output.size(); ++i)
                    EXPECT_LE(std::abs(output[i] - expected[i]), 3e-4f + 8e-4f*std::abs(expected[i])) << suffix << '[' << i << ']';
                if (id == deepseek4::DSPARK_ROUTE_IDS) EXPECT_EQ(output, expected);
                if (scenario == 1)
                {
                    auto &previous = firstPost[l][n];
                    if (previous.empty()) previous = output;
                    else EXPECT_EQ(std::memcmp(previous.data(), output.data(), output.size()*sizeof(float)), 0) << suffix;
                }
            }
        }
    }
}
