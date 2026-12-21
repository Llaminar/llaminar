/** @file DeepSeekV4CountedUnindexedReplay.inc
 * @brief Compare captured window and HCA pre-sums with separate Hopper ingress and sparse/Wo.
 *
 * The grouped fixture supplies the real reduced post program. Its input stands in for the
 * independent TP sum, so only the local pre-sum and its persistent side effects are scored.
 * The oracle uses the separate entries on the same buffers after restoring their starting
 * contents. Never substitute probe kernels in the graph being checked.
 */

void DeepSeekV4CUDAKernels::replayCountedUnindexed(GroupedReplay scenario,
    const llaminar2::deepseek4::cuda::PackedPrefillPostAttentionProgram &post,
    llaminar2::DeviceRowRange rows, DeviceBuffer<int> &live, int ordinal, std::uint64_t generation)
{
    namespace ll = llaminar2;
    namespace backend = ll::deepseek4::cuda;
    namespace wo = backend::split_output;
    using Projection = ll::cuda::FloatingDecodeProjection;
    using Grid = backend::DenseTPPrefillGridControl;
    constexpr int heads = 32, dim = 512, hidden = 4096, copies = 4, rank = 1024, mix = 24;
    constexpr int window = 128, ratio = 128, poolRows = 8, groups = 4, stripeK = heads * dim / groups;
    constexpr int columns = 1024, fullK = groups * columns;
    constexpr PackedKVEntryFormat format{dim, 64};
    const bool hca = scenario == GroupedReplay::JoinedHCA;
    const auto device = ll::DeviceId::cuda(ordinal);
    const auto capacity = static_cast<int>(rows.physicalRows());
    ASSERT_EQ(capacity, 256);
    const RowExtent extent{capacity, live.data};
    const auto reserve = ll::NativeCoResidencyReservation::reserveProcessors(1u);
    const auto rope = RopePolicy::make(64, 10000.f, 0, 1.f, 32.f, 1.f);
    DeviceBuffer<int> positions(capacity);
    DeviceBuffer<float> trunk(capacity * copies * hidden), mixer(mix * hidden * copies), mixes(capacity * mix),
        gain(hidden), base(mix), scale(3), norm(capacity * hidden), factors(capacity * copies), comb(capacity * copies * copies),
        qGain(rank), kvGain(dim), qA(capacity * rank), qB(capacity * heads * dim), rawKV(capacity * dim),
        compressed(rawKV.count), scores(rawKV.count), ape(ratio * dim), carry(2 * ratio * dim), carryScores(carry.count),
        sinks(heads), attention(qB.count), stripe(capacity * fullK), partial(capacity * hidden);
    DeviceBuffer<std::uint8_t> ring(window * format.entryBytes()), pool(poolRows * format.entryBytes());
    const PrefillDecodedKVLayout decodedLayout(dim, poolRows, window, capacity);
    DeviceBuffer<std::uint16_t> qaWeight(hidden * rank), qbWeight(heads * dim * rank), kvWeight(hidden * dim),
        compressWeight(hidden * dim), scoreWeight(hidden * dim), low(groups * columns * stripeK), high(hidden * fullK),
        ingressBank(prefillIngressSplitLayout(capacity, copies * hidden, hidden, rank, mix).bytes() / 2),
        decoded(decodedLayout.bytes() / 2), planes(prefillOutputSplitBytes(capacity, groups, stripeK, fullK) / 2);
    // Retire setup reads before temporary host vectors or weight words are reused.
    const auto stage = [&]<class T>(DeviceBuffer<T> &buffer, const std::vector<T> &values) {
        ASSERT_EQ(buffer.count, values.size());
        upload(buffer, values);
        CUDA_OK(cudaStreamSynchronize(stream_));
    };
    const auto trunkInput = randomVector(trunk.count, 717, 0.125f);
    stage(mixer, randomVector(mixer.count, 718, 0.015625f));
    stage(ape, randomVector(ape.count, 719, 0.125f));
    stage(sinks, randomVector(heads, 720, 0.0625f));
    stage(base, std::vector<float>(mix));
    for (auto *g : {&gain, &qGain, &kvGain, &scale}) stage(*g, std::vector<float>(g->count, 1.f));
    // Exactly encodable signed powers of two, with a different pattern per matrix.
    std::mt19937 rng(721);
    std::vector<std::uint16_t> words;
    for (auto *w : {&qaWeight, &kvWeight, &compressWeight, &scoreWeight, &low, &high, &qbWeight})
    {
        words.resize(w->count);
        for (auto &x : words) x = static_cast<std::uint16_t>((rng() & 0x8000u) | 0x3c80u);
        stage(*w, words);
    }
    const QueryFP8Job job{{3, QueryFP8Role::Main}, QueryFP8Layout(heads * dim, rank), "hca.query"};
    std::vector<std::uint8_t> bytes(job.layout.plane().bytes());
    std::vector<std::uint16_t> scratch(QueryFP8Layout::packRows * rank);
    packQueryFP8(job.layout, scratch, bytes, [&](std::size_t offset, std::span<std::byte> destination) {
        std::memcpy(destination.data(), reinterpret_cast<const std::byte *>(words.data()) + offset, destination.size());
    });
    auto owner = std::make_shared<ll::LoadOrchestrator>(ll::getBackendFor(device), ll::kTestOnlyUnadmittedGPUAllocation);
    owner->addDevice(ordinal);
    job.plan(*owner, ordinal);
    owner->allocate(bytes.size(), 1);
    ll::WeightJob weight{};
    weight.name = job.slot;
    weight.host_raw_data = bytes.data();
    weight.raw_bytes = bytes.size();
    weight.format = ll::RepackFormat::RAW_FP;
    weight.N = job.layout.records();
    weight.K = job.layout.recordBytes;
    owner->addWeightJob(ordinal, weight);
    owner->load();
    const auto matrix = [](auto &w, int n, int k, auto &out) {
        return backend::DecodeProjectionOutput{Projection{Projection::Encoding::BF16, w.data, n, k}, out.data, n};
    };
    backend::DecodeIngressBinding ops{
        .mixes = {Projection{Projection::Encoding::FP32, mixer.data, mix, copies * hidden}, mixes.data, mix},
        .read = {.extent = extent, .hc = copies, .hidden = hidden, .trunk = trunk.data, .mixes = mixes.data,
            .scale = scale.data, .base = base.data, .gain = gain.data, .output = norm.data, .post = factors.data, .comb = comb.data},
        .queryA = matrix(qaWeight, rank, hidden, qA),
        .queryBottleneck = {extent, 1, rank, true, 1e-6f, qGain.data, RopePolicy{.ropeDim = 0}, false,
            ActivationQuant::None, positions.data, qA.data},
        .queryB = matrix(qbWeight, heads * dim, rank, qB),
        .queryFinish = {extent, heads, dim, true, 1e-6f, nullptr, rope, false, ActivationQuant::None, positions.data, qB.data},
        .rawKV = matrix(kvWeight, dim, hidden, rawKV),
        .rawFinish = {extent, 1, dim, true, 1e-6f, kvGain.data, rope, false, ActivationQuant::FP8NopeBF16Rope,
            positions.data, rawKV.data}};
    backend::PrefillIngressBinding source{.rows = rows, .operators = ops,
        .queryArithmetic = PrefillQueryArithmetic::CountedDenseTensorParallel, .fusedSparseQuery = hca, .bf16Trunk = true,
        .queryWeights = {job.bind(owner, ordinal)}, .splitPlanes = {ingressBank.data, ingressBank.count}};
    if (hca)
    {
        source.operators.compressor = backend::DecodeCompressorInputs{matrix(compressWeight, dim, hidden, compressed),
            matrix(scoreWeight, dim, hidden, scores)};
        const CompressorGeometry geometry{ratio, dim, poolRows, CompressedStream::Attention, 64};
        source.compressedAttention = backend::IngressCompactStateBinding{{extent, geometry, positions.data, compressed.data,
            scores.data, ape.data, carry.data, carryScores.data, kvGain.data, 1e-6f, rope, pool.data}, carry.data, carryScores.data};
    }
    const auto ingress = backend::PrefillIngressProgram::prepare(device, source, generation, reserve);
    const RawStoreArgs raw{extent, format, window, positions.data, rawKV.data, ring.data};
    const auto cut = std::make_shared<wo::FusedWoOutputCut>(wo::FusedWoOutputCut{
        {rows, raw, {attention.data, low.data, stripe.data, groups, columns, stripeK},
            {stripe.data, high.data, partial.data, 1, hidden, fullK}, planes.data, true},
        FusedWoAOperandLayout::bind(capacity, heads, dim, groups, stripeK, attention.count * sizeof(float)),
        reinterpret_cast<std::uint16_t *>(attention.data)});
    backend::NativeAttentionBinding binding{.rows = rows,
        .attention = {extent, heads, format, window, hca ? ratio : 0, 0, hca ? CompressedAccess::All : CompressedAccess::None,
            1.f / std::sqrt(float(dim)), rope, positions.data, qB.data, rawKV.data, ring.data,
            hca ? pool.data : nullptr, nullptr, sinks.data, attention.data},
        .raw = raw, .phase = backend::NativeAttentionPhase::CountedTensorParallelPrefill, .fusedWo = cut,
        .sparseImage = hca ? SparseQueryImage::TransposedBF16 : SparseQueryImage::FloatHeads,
        .ingress = backend::CountedIngressCut::Joined};
    if (hca) binding.decoded = backend::NativeDecodedKVBinding{decoded.data, decodedLayout};
    const auto native = backend::NativeAttentionProgram::prepare(device, binding, generation, reserve);
    Grid grid(device, rows, positions.data, false, hca ? Grid::WoCut::FusedTransposed : Grid::WoCut::JoinedWindow,
        CountedRoutedArithmetic::GroupedBF16);
    ASSERT_TRUE(grid.joinsIngress());
    using Role = Grid::Role;
    grid.bind(post, stream_, generation);
    grid.bind(ingress, stream_, generation);
    grid.bind(native, stream_, generation);
    EXPECT_THROW(grid.record(Role::Ingress, stream_, generation), std::invalid_argument);
    EXPECT_THROW(grid.record(Role::Attention, stream_, generation + 1), std::invalid_argument);
    EXPECT_THROW(native.record(stream_, generation), std::logic_error);
    ll::CUDAGraphCapture joined(stream_, ordinal), separate(stream_, ordinal);
    ASSERT_TRUE(separate.beginCapture());
    ingress.record(stream_, generation);
    ASSERT_TRUE(separate.endCapture());
    ASSERT_TRUE(separate.instantiate());
    ASSERT_TRUE(joined.beginCapture());
    grid.record(Role::Attention, stream_, generation);
    grid.record(Role::Post, stream_, generation);
    ASSERT_TRUE(joined.endCapture());
    ASSERT_TRUE(joined.instantiate());
    EXPECT_EQ(joined.loweredLiveLaunchSiteCount(), 2u);
    // The standalone reader has its own slab and live sparse grid. No production row replay.
    const auto *entry = wo::prepareFusedWoEntry(hca ? wo::FusedWoMember::Transposed : wo::FusedWoMember::Window);
    cudaDeviceProp hardware{};
    CUDA_OK(cudaGetDeviceProperties(&hardware, ordinal));
    const unsigned resident = 2u * (hardware.multiProcessorCount - 1u);
    using Scratch = wo::FusedWoArguments::SparseScratch;
    wo::FusedWoArguments args{binding.attention, hca ? Scratch{.decoded = *binding.decoded} : Scratch{.window = {}}, cut->projection,
        cut->stripeLayout, cut->stripeActivation, resident};
    auto maps = wo::bindFusedDescriptors(cut->projection, cut->stripeActivation);
    void *params[]{&args, &maps};
    const auto snapshot = [&] {
        std::vector<std::uint8_t> out;
        const auto append = [&](const auto &buffer) {
            const auto v = download(buffer);
            const auto *p = reinterpret_cast<const std::uint8_t *>(v.data());
            out.insert(out.end(), p, p + v.size() * sizeof(v[0]));
        };
        append(partial); append(ring); append(pool); append(carry); append(carryScores);
        append(factors); append(comb); append(trunk);
        return out;
    };
    std::vector<std::vector<std::uint8_t>> reference;
    for (int pass = 0; pass < 3; ++pass)
    {
        for (auto *b : {&carry, &carryScores, &factors, &comb, &partial}) stage(*b, std::vector<float>(b->count));
        for (auto *b : {&ring, &pool}) stage(*b, std::vector<std::uint8_t>(b->count));
        unsigned first = 0, index = 0;
        for (unsigned count : {256u, 127u, 0u, 1u, 129u, 63u, 256u})
        {
            SCOPED_TRACE(::testing::Message() << "pass=" << pass << " first=" << first << " count=" << count);
            std::vector<int> pos(capacity, -1);
            std::iota(pos.begin(), pos.begin() + count, int(first));
            stage(positions, pos);
            stage(live, std::vector<int>{int(count)});
            stage(trunk, trunkInput);
            if (!pass)
            {
                ASSERT_TRUE(separate.launch());
                const auto blocks = hca ? prefillDecodedKVGrid(prefillDecodedKVWork(first, count, ratio, window), 1, 8, resident)
                                        : std::min(resident, count * (heads / kDeepSeekV4SparseAttentionHeadTile));
                if (blocks) CUDA_OK(cudaLaunchCooperativeKernel(entry, dim3(blocks), dim3(256), params, wo::kFusedWoDynamicShared, stream_));
            }
            else ASSERT_TRUE(joined.launch());
            CUDA_OK(cudaStreamSynchronize(stream_));
            auto image = snapshot();
            if (!pass)
            {
                if (count) ASSERT_TRUE(std::any_of(image.begin(), image.begin() + count * hidden * 2, [](auto b) { return b != 0; }));
                reference.emplace_back(std::move(image));
            }
            else ASSERT_TRUE(reference.at(index) == image) << "Wo partial, raw ring, compressor or HC state changed";
            ++index;
            first += count;
        }
    }
    // A second capture isolates the selector. Preserve both cooperative node
    // handles, replacing only this witness graph's work kernels after capture.
    ll::CUDAGraphCapture witness(stream_, ordinal);
    ASSERT_TRUE(witness.beginCapture());
    grid.record(Role::Attention, stream_, generation);
    grid.record(Role::Post, stream_, generation);
    ASSERT_TRUE(witness.endCapture());
    DeviceBuffer<unsigned> submitted(12);
    unsigned selectors = 0, pres = 0, posts = 0;
    const auto observe = [&](auto &&self, cudaGraph_t graph) -> void {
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
            }
            if (type != cudaGraphNodeTypeKernel) continue;
            cudaKernelNodeParams params{};
            CUDA_OK(cudaGraphKernelNodeGetParams(node, &params));
            const char *entryName = nullptr;
            CUDA_OK(cudaFuncGetName(&entryName, params.func));
            const std::string_view name(entryName);
            if (name.contains("selectJoinedUnindexedLayer")) { ++selectors; continue; }
            const bool pre = name.contains("countedUnindexedPreAttention");
            ASSERT_TRUE(pre || name.contains("groupedBF16SharedFP8Post")) << name;
            if (pre) ++pres; else ++posts;
            auto *slot = submitted.data + (pre ? 0 : 6);
            void *argsForProbe[]{&slot};
            params.func = backend::test_detail::submittedGridProbeEntry();
            params.sharedMemBytes = 0;
            params.kernelParams = argsForProbe;
            CUDA_OK(cudaGraphKernelNodeSetParams(node, &params));
        }
    };
    ASSERT_NO_FATAL_FAILURE(observe(observe, witness.graph()));
    ASSERT_EQ(selectors, 1u);
    ASSERT_EQ(pres, 1u);
    ASSERT_EQ(posts, 1u);
    ASSERT_TRUE(witness.instantiate());
    for (int count : {capacity, 1, 0, 7, capacity})
    {
        std::vector<int> pos(capacity, -1);
        std::iota(pos.begin(), pos.begin() + count, 0);
        stage(positions, pos);
        stage(live, std::vector<int>{count});
        stage(submitted, std::vector<unsigned>(submitted.count));
        ASSERT_TRUE(witness.launch());
        CUDA_OK(cudaStreamSynchronize(stream_));
        const auto actual = download(submitted);
        EXPECT_EQ(actual[0], count ? resident : 0u);
        EXPECT_EQ(actual[3], count ? 256u : 0u);
        EXPECT_EQ(actual[6], groupedPostLiveBlocks(count, resident / 2));
        EXPECT_EQ(actual[9], count ? kGroupedBF16PostThreads : 0u);
    }
    grid.retire(Role::Ingress);
    EXPECT_THROW(grid.record(Role::Attention, stream_, generation), std::invalid_argument);
}
