// Included in the MXFP4 shape replay. Compare two real TP suffix captures
// on identical local routed weights and reduced HC inputs. The shared FFN is
// identically zero in both encodings, selecting distinct physical owners.
if (hopper && backend::prefillDecodedKVCompiled() && mxShape && width == 4096 && packed == &nativeFormat)
{
    auto fragmentRuntime = originalRuntime;
    auto &local = fragmentRuntime.front();
    // Pointer-free replay of the original TP0 half of an F-sharded family.
    // Serving still binds the authenticated family, never this test record.
    struct FragmentRecord
    {
        llaminar2::MoEOverlayJointRouteTarget target;
        std::uint32_t hidden, full, first, columns;
    };
    const FragmentRecord fragment{llaminar2::MoEOverlayJointRouteTarget::fromOriginalCohort(experts, 0, 0, 0),
        unsigned(width), unsigned(2 * intermediate), 0u, unsigned(intermediate)};
    local.intermediate_shard = std::bit_cast<llaminar2::DeviceMoEIntermediateShardBinding>(fragment);
    local.participant_id = 0;
    local.participant_count = 2;
    auto &bank = local.banks[0];
    for (int e = 0; e < experts; ++e)
    {
        bank.resident_participant_mask[e] = 0;
        bank.overlay_route_participant[e] = fragment.target.cohortTarget();
        auto &record = bank.experts[e];
        record.owner_participant = -1;
        record.projection_set = llaminar2::DeviceMoEProjectionSet::IntermediateShard;
        using Flags = llaminar2::DeviceMoEExpertFlags;
        record.flags = llaminar2::toMoEExpertFlags(Flags::Valid | Flags::Resident | Flags::LocalCompute);
        ASSERT_EQ(llaminar2::selectMoEIntermediateShardRow(local.intermediate_shard, bank, e, 0).disposition,
            llaminar2::MoEIntermediateShardRowDisposition::Local);
    }
    upload(runtime, fragmentRuntime);
    upload(residual, randomVector(residual.count, 8282u, 0.21875f));
    upload(demandWriter, std::vector<std::uint32_t>{history::makeHistogramWriterState(0, false)});
    constexpr int sharedWidth = 1024;
    DeviceBuffer<std::uint16_t> rounded(countedPrefillPostRoundedBytes(capacity, width) / sizeof(std::uint16_t));
    DeviceBuffer<std::uint16_t> zeros16(width * sharedWidth);
    DeviceBuffer<float> zeros32(width * sharedWidth);
    upload(zeros16, std::vector<std::uint16_t>(zeros16.count));
    upload(zeros32, std::vector<float>(zeros32.count));
    const auto captureDown = [&](llaminar2::CUDAGraphCapture &target, Weight::Encoding encoding, const void *matrix,
                                 std::string_view expected) {
        auto b = suffixBinding;
        b.boundary = backend::DeviceOnlyPostAttention{backend::NativePrefillLocalOwnership::LocalIntermediateShard};
        b.terminal = HCWriteArgs{.hidden = width};
        b.routed.demand = llaminar2::MoEGroupedPlanDemand::None;
        b.shared = backend::DenseSharedPrefillBinding{
            {Weight{encoding, matrix, sharedWidth, width}, sharedGate.data, sharedWidth},
            {Weight{encoding, matrix, sharedWidth, width}, sharedUp.data, sharedWidth},
            {Weight{encoding, matrix, width, sharedWidth}, shared.data, width},
            clampPolicy, span(sharedCodes), span(sharedScales)};
        const auto program = backend::PackedPrefillPostAttentionProgram::prepareWithRoundedInput(
            device, b, span(rounded), generation, reserve);
        ASSERT_TRUE(target.beginCapture());
        program.record(stream_, generation);
        ASSERT_TRUE(target.endCapture());
        // Deferred launches can own their selector and work in a child graph.
        unsigned matches = 0;
        const auto inspect = [&](auto &&self, cudaGraph_t graph) -> void {
            std::size_t n = 0;
            CUDA_OK(cudaGraphGetNodes(graph, nullptr, &n));
            std::vector<cudaGraphNode_t> nodes(n);
            CUDA_OK(cudaGraphGetNodes(graph, nodes.data(), &n));
            for (auto node : nodes)
            {
                cudaGraphNodeType type{};
                CUDA_OK(cudaGraphNodeGetType(node, &type));
                if (type == cudaGraphNodeTypeGraph)
                {
                    cudaGraph_t child{};
                    CUDA_OK(cudaGraphChildGraphNodeGetGraph(node, &child));
                    self(self, child);
                    continue;
                }
                if (type != cudaGraphNodeTypeKernel) continue;
                cudaKernelNodeParams params{};
                CUDA_OK(cudaGraphKernelNodeGetParams(node, &params));
                const char *entry = nullptr;
                CUDA_OK(cudaFuncGetName(&entry, params.func));
                ASSERT_NE(entry, nullptr);
                matches += std::string_view(entry).find(expected) != std::string_view::npos;
            }
        };
        ASSERT_NO_FATAL_FAILURE(inspect(inspect, target.graph()));
        ASSERT_EQ(matches, 1u) << expected;
        ASSERT_TRUE(target.instantiate());
    };
    llaminar2::CUDAGraphCapture sharedTotals(stream_, ordinal), registerTotals(stream_, ordinal);
    ASSERT_NO_FATAL_FAILURE(captureDown(sharedTotals, Weight::Encoding::FP32, zeros32.data,
        "nativePrefillInlinePostAttentionKernel"));
    ASSERT_NO_FATAL_FAILURE(captureDown(registerTotals, Weight::Encoding::BF16, zeros16.data,
        "nativePrefillPairedSharedPostAttentionKernel"));
    const auto reducedInput = randomVector(wo.count, 8281u, 0.125f);
    for (const int active : {capacity, 17, 0, 1, capacity})
    {
        SCOPED_TRACE(active);
        upload(live, std::vector<std::int32_t>{701, active, 903});
        const auto runDown = [&](llaminar2::CUDAGraphCapture &target) {
            reset();
            upload(wo, reducedInput);
            ASSERT_TRUE(target.launch());
        };
        ASSERT_NO_FATAL_FAILURE(runDown(sharedTotals));
        const auto expectedCompact = download(compact), expectedRouted = download(routed), expectedCombined = download(combined);
        const auto expectedDirectory = download(directory);
        ASSERT_NO_FATAL_FAILURE(runDown(registerTotals));
        ASSERT_NO_FATAL_FAILURE(compareBytes(download(compact), expectedCompact, "paired Down including row guards"));
        ASSERT_NO_FATAL_FAILURE(compareBytes(download(routed), expectedRouted, "paired ordered route fold"));
        ASSERT_NO_FATAL_FAILURE(compareBytes(download(combined), expectedCombined, "paired combined output"));
        ASSERT_EQ(download(directory), expectedDirectory);
        if (active)
        {
            const auto actualCounts = download(counts);
            ASSERT_EQ(actualCounts[0], active);
            ASSERT_NE(expectedCompact[0], guard);
            ASSERT_TRUE(std::isfinite(expectedCompact[0]));
            if (active == 2049) ASSERT_EQ((actualCounts[0] + 63) / 64, 33);
        }
    }
    upload(runtime, originalRuntime);
}
