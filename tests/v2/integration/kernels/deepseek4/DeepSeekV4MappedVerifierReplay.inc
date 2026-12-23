/**
 * @file DeepSeekV4MappedVerifierReplay.inc
 * @brief Exact verifier rows with CPU-owned experts, against the same rows with every expert on this GPU.
 *
 * Included inside replayGroupedPost with its published two-card shard. With CPU experts the post grid may only write raw
 * Down fragments into the route slots: the cohort weights and folds them later. The host repeats that fold on the
 * fragments of an all-local placement and must obtain the bytes of the local program, which does it on the device.
 */
{
    using SharedFormat = ll::DeviceMoEWeightFormat;
    using Route = ll::MoEOverlayRouteTarget;
    constexpr float untouched = -7403.25f;
    const auto bf16 = [&](DeviceBuffer<std::uint16_t> &buffer, unsigned seed) {
        const auto values = randomVector(buffer.count, seed, 0.03125f);
        std::vector<std::uint16_t> words(values.size());
        std::ranges::transform(values, words.begin(), [](float v) { return static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(v) >> 16); });
        uploadInput(buffer, words);
    };
    ASSERT_NO_FATAL_FAILURE(bf16(sg, 6121u));
    ASSERT_NO_FATAL_FAILURE(bf16(su, 6131u));
    ASSERT_NO_FATAL_FAILURE(bf16(sd, 6133u));
    std::vector<int> routes(slots);
    for (int i = 0; i < slots; ++i) routes[i] = (i * 37 + i / topK) % experts;
    ASSERT_NO_FATAL_FAILURE(uploadInput(hash, routes));

    // Every third expert belongs to the CPU cohort of the second tier.
    const auto external = [](int expert) { return expert % 3 == 1; };
    auto mixedRuntime = hostRuntime;
    for (int expert = 0; expert < experts; ++expert)
        if (external(expert))
        {
            auto &bank = mixedRuntime.front().banks[0];
            bank.local_compute_mask[expert] = 0;
            bank.overlay_route_participant[expert] = Route::cohort(1).word();
            bank.experts[expert] = {.logical_expert_id = expert, .owner_participant = -1, .local_slot = -1};
            ASSERT_EQ(ll::selectMoEIntermediateShardRow(source.intermediate_shard, bank, expert, participant).disposition,
                ll::MoEIntermediateShardRowDisposition::Remote);
        }

    const auto exactBinding = [&](int rows, bool cpuExperts) {
        auto exact = binding;
        const RowExtent fixed{rows, nullptr};
        exact.rows = ll::DeviceRowRange::fullyActive(rows);
        std::get<backend::ReducedAttentionHCBinding>(exact.attention).trunk.extent = fixed;
        exact.ffnRead.extent = fixed;
        exact.shared.reset();
        exact.verifierShared = backend::FloatingVerifierSharedBinding{
            {sg.data, localF, hidden}, {su.data, localF, hidden}, {sd.data, hidden, localF},
            SharedFormat::BF16, activationPolicy, span(sharedGate), span(shared)};
        if (!cpuExperts)
        {
            exact.boundary = backend::DeviceOnlyPostAttention{backend::NativePrefillLocalOwnership::LocalIntermediateShard};
            exact.routed.canonical = {};
            exact.routed.routed = span(routed);
            exact.combined = span(combined);
        }
        return exact;
    };
    // The admission must refuse what this entry cannot serve, before anything reaches a card.
    {
        auto bad = exactBinding(capacity, true);
        bad.combined = span(combined);
        EXPECT_THROW((void)backend::PackedPrefillPostAttentionProgram::prepareExactVerifier(device, bad, generation), std::invalid_argument);
        bad = exactBinding(capacity, true);
        bad.routed.canonical = {};
        EXPECT_THROW((void)backend::PackedPrefillPostAttentionProgram::prepareExactVerifier(device, bad, generation), std::invalid_argument);
        DeviceBuffer<float> bank(capacity * hidden);
        bad = exactBinding(capacity, true);
        bad.dsparkTape = backend::DSparkHCTape{span(bank), capacity, 1, 0};
        EXPECT_THROW((void)backend::PackedPrefillPostAttentionProgram::prepareExactVerifier(device, bad, generation), std::invalid_argument);
    }

    struct Result { std::vector<float> slots, weights, shared, routed, combined, ids; std::vector<int> inverse; };
    const auto run = [&](ll::CUDAGraphCapture &capture, const std::vector<ll::DeviceMoELayerRuntime> &placement, Result &out) {
        const std::vector<float> fill(slots * hidden, untouched);
        uploadInput(runtime, placement);
        for (auto *bank : {&canonical, &compact}) uploadInput(*bank, fill);
        for (auto *bank : {&routed, &combined, &shared}) uploadInput(*bank, std::vector<float>(bank->count, untouched));
        uploadInput(prior, priorValues);
        ASSERT_TRUE(capture.launch());
        CUDA_OK(cudaStreamSynchronize(stream_));
        out = {download(canonical), download(weights), download(shared), download(routed), download(combined), download(ids), download(inverse)};
    };
    const auto record = [&](ll::CUDAGraphCapture &capture, int rows, bool cpuExperts) {
        const auto exact = backend::PackedPrefillPostAttentionProgram::prepareExactVerifier(device, exactBinding(rows, cpuExperts), generation);
        ASSERT_TRUE(capture.beginCapture());
        exact.record(stream_, generation);
        ASSERT_TRUE(capture.endCapture());
        EXPECT_EQ(capture.computeNodeCount(), 1u);
        ASSERT_TRUE(capture.instantiate());
    };
    const auto same = [](const auto &a, const auto &b, std::size_t first, std::size_t count) {
        return std::memcmp(a.data() + first, b.data() + first, count * sizeof(a[0])) == 0;
    };
    const auto blank = [&](const std::vector<float> &v, std::size_t first) {
        return std::all_of(v.begin() + first, v.end(), [&](float x) { return x == untouched; });
    };
    Result widest;
    for (int rows = capacity; rows >= 1; --rows)
    {
        SCOPED_TRACE(rows);
        const auto liveSlots = static_cast<std::size_t>(rows) * topK, cells = static_cast<std::size_t>(rows) * hidden;
        ll::CUDAGraphCapture localGraph(stream_, ordinal), mappedGraph(stream_, ordinal);
        ASSERT_NO_FATAL_FAILURE(record(localGraph, rows, false));
        ASSERT_NO_FATAL_FAILURE(record(mappedGraph, rows, true));
        Result local, raw, mixed, again;
        ASSERT_NO_FATAL_FAILURE(run(localGraph, hostRuntime, local));
        ASSERT_NO_FATAL_FAILURE(run(mappedGraph, hostRuntime, raw));
        // One recorded graph serves every placement: the bank decides which routes are local.
        ASSERT_NO_FATAL_FAILURE(run(mappedGraph, mixedRuntime, mixed));
        ASSERT_NO_FATAL_FAILURE(run(mappedGraph, hostRuntime, again));

        for (std::size_t cell = 0; cell < cells; ++cell)
        {
            const auto row = cell / hidden, column = cell % hidden;
            volatile float sum = 0.0f;
            for (int k = 0; k < topK; ++k)
            {
                volatile float weighted = raw.weights[row * topK + k] * raw.slots[(row * topK + k) * hidden + column];
                sum = sum + weighted;
            }
            volatile float total = raw.shared[cell] + sum;
            ASSERT_EQ(std::bit_cast<std::uint32_t>(float(sum)), std::bit_cast<std::uint32_t>(local.routed[cell])) << "routed sum at " << cell;
            ASSERT_EQ(std::bit_cast<std::uint32_t>(float(total)), std::bit_cast<std::uint32_t>(local.combined[cell])) << "FFN sum at " << cell;
        }
        // A row holds exactly its table's experts, ordered by router weight. Placement must not change that order.
        for (int row = 0; row < rows; ++row)
        {
            std::vector<int> expected(routes.begin() + row * topK, routes.begin() + (row + 1) * topK), chosen(topK);
            std::transform(mixed.ids.begin() + row * topK, mixed.ids.begin() + (row + 1) * topK, chosen.begin(), [](float id) { return static_cast<int>(id); });
            std::ranges::sort(expected);
            std::ranges::sort(chosen);
            ASSERT_EQ(chosen, expected) << "experts of row " << row;
        }
        EXPECT_TRUE(same(mixed.ids, local.ids, 0, liveSlots) && same(mixed.weights, local.weights, 0, liveSlots));
        std::size_t owned = 0;
        for (std::size_t slot = 0; slot < liveSlots; ++slot)
        {
            const bool cpu = external(static_cast<int>(mixed.ids[slot]));
            owned += !cpu;
            EXPECT_EQ(mixed.inverse[slot] == -1, cpu) << slot;
            const auto *actual = mixed.slots.data() + slot * hidden;
            if (cpu) EXPECT_TRUE(std::all_of(actual, actual + hidden, [](float v) { return std::bit_cast<std::uint32_t>(v) == 0u; })) << slot;
            else EXPECT_TRUE(same(mixed.slots, raw.slots, slot * hidden, hidden)) << slot;
        }
        EXPECT_GT(owned, 0u);
        EXPECT_LT(owned, liveSlots);
        EXPECT_TRUE(same(mixed.shared, local.shared, 0, cells));
        EXPECT_TRUE(same(again.slots, raw.slots, 0, raw.slots.size()));
        for (const auto *result : {&raw, &mixed})
        {
            EXPECT_TRUE(blank(result->slots, liveSlots * hidden) && blank(result->shared, cells));
            // The local sums have no owner here.
            EXPECT_TRUE(blank(result->routed, 0) && blank(result->combined, 0));
        }
        // A narrower forward is a prefix of the widest one.
        if (rows == capacity) widest = mixed;
        else EXPECT_TRUE(same(mixed.slots, widest.slots, 0, liveSlots * hidden) && same(mixed.shared, widest.shared, 0, cells));
    }
}
