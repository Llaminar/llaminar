/** @file DeepSeekV4CountedPreSumReplay.inc
 * @brief Compare captured window, HCA and indexed pre-sums with separate Hopper stages.
 *
 * The grouped fixture supplies the real reduced post program. Its input stands in for the
 * independent TP sum, so only the local pre-sum and its persistent side effects are scored.
 * The oracle uses the separate entries on the same buffers after restoring their starting
 * contents. Never substitute probe kernels in the graph being checked.
 */

void DeepSeekV4CUDAKernels::replayCountedPreSum(GroupedReplay scenario, WoReplay woMode, DeviceBuffer<float> &postTrunk,
    const llaminar2::deepseek4::cuda::PackedPrefillPostAttentionProgram &post,
    const llaminar2::deepseek4::cuda::PackedPrefillPostAttentionProgram &oraclePost, DeviceBuffer<int> &visits,
    llaminar2::DeviceRowRange rows, DeviceBuffer<int> &live, int ordinal, std::uint64_t generation, bool priorTape,
    const llaminar2::deepseek4::cuda::PackedPrefillPostAttentionProgram *keptPost, DeviceBuffer<int> *keptRow)
{
    namespace ll = llaminar2;
    namespace backend = ll::deepseek4::cuda;
    namespace wo = backend::split_output;
    using Projection = ll::cuda::FloatingDecodeProjection;
    using Grid = backend::DenseTPPrefillGridControl;
    const bool variable = usesVariableHeads(scenario);
    constexpr int hidden = 4096, copies = 4, rank = 1024, mix = 24, window = 128, columns = 1024;
    const int dim = variable ? 320 : 512, stripeK = 8 * dim;
    const int indexHeads = variable ? 32 : 64, indexDim = variable ? 64 : 128, top = variable ? 257 : 512;
    const int groups = scenario == GroupedReplay::InteriorHCA ? 3 : scenario == GroupedReplay::InteriorCSA ? 2 : 4;
    const int heads = groups * 8, fullK = groups * columns;
    const PackedKVEntryFormat format{dim, 64};
    const bool exact = usesExactTrunk(scenario);
    const bool general = usesGeneralIngress(scenario);
    const bool nativeWo = woMode != WoReplay::Split;
    const bool pipelined = woMode == WoReplay::NativeQ8;
    ASSERT_FALSE(nativeWo && peer_); // Only transposed split outputs read rank-major IDs.
    SCOPED_TRACE(::testing::Message() << "general=" << general << " nativeWo=" << nativeWo << " q8=" << pipelined);
    const auto family = exact ? CountedRoutedArithmetic::ExactQ8 : CountedRoutedArithmetic::GroupedBF16;
    using Contract = backend::pre_attention::Ingress;
    const bool terminal = groupedTerminal(scenario);
    const bool fp32Sum = exact || terminal || nativeWo;
    const bool csa = scenario == GroupedReplay::VariableCSA || scenario == GroupedReplay::JoinedDecoded || scenario == GroupedReplay::JoinedCSA ||
        scenario == GroupedReplay::InteriorCSA || scenario == GroupedReplay::ExactCSA || scenario == GroupedReplay::GeneralCSA;
    const bool hasPool = csa || scenario == GroupedReplay::JoinedHCA || scenario == GroupedReplay::ExactHCA ||
        scenario == GroupedReplay::GeneralHCA || scenario == GroupedReplay::VariableHCA ||
        scenario == GroupedReplay::TerminalHCA || scenario == GroupedReplay::InteriorHCA;
    const bool transposedWindow = scenario == GroupedReplay::TransposedWindow;
    const bool transposed = (hasPool || transposedWindow) && !fp32Sum && heads == 32;
    const int ratio = csa ? 4 : 128, poolRows = csa ? 768 : 8, wide = csa ? 2 * dim : dim;
    const auto device = ll::DeviceId::cuda(ordinal);
    const auto capacity = static_cast<int>(rows.physicalRows());
    const auto physical = static_cast<unsigned>(capacity);
    const bool shortBucket = physical < kSplitOutputRows;
    ASSERT_TRUE(capacity == 256 || (exact && shortBucket && capacity > 0));
    const RowExtent extent{capacity, live.data};
    cudaDeviceProp hardware{};
    CUDA_OK(cudaGetDeviceProperties(&hardware, ordinal));
    // Force the second participant to cover 64 progress lanes with 32 CTAs.
    const auto reserve = ll::NativeCoResidencyReservation::reserveProcessors(
        peer_ && peer_->participant ? hardware.multiProcessorCount - 16u : 1u);
    const auto rope = RopePolicy::make(64, 10000.f, 0, 1.f, 32.f, 1.f);
    DeviceBuffer<int> positions(capacity);
    DeviceBuffer<float> trunk(capacity * copies * hidden), mixer(mix * hidden * copies), mixes(capacity * mix),
        gain(hidden), base(mix), scale(3), norm(capacity * hidden), factors(capacity * copies), comb(capacity * copies * copies),
        qGain(rank), kvGain(dim), qA(capacity * rank), qB(capacity * heads * dim), rawKV(capacity * dim),
        compressed(capacity * wide), scores(compressed.count), ape(ratio * wide), carry(2 * ratio * wide), carryScores(carry.count),
        sinks(heads), attention(qB.count), stripe(capacity * fullK), partial(capacity * hidden);
    DeviceBuffer<std::uint8_t> ring(window * format.entryBytes()), pool(poolRows * format.entryBytes());
    const PrefillDecodedKVLayout decodedLayout(dim, poolRows, window, capacity);
    DeviceBuffer<std::uint16_t> qaWeight(hidden * rank), qbWeight(heads * dim * rank), kvWeight(hidden * dim),
        compressWeight(hidden * wide), scoreWeight(hidden * wide), low(groups * columns * stripeK), high(hidden * fullK),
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
    const auto prepareQuery = [&](const ProjectionFP8Job &job) {
        std::vector<std::uint8_t> bytes(job.layout.plane().bytes());
        std::vector<std::uint16_t> scratch(ProjectionFP8Layout::packCells);
        packProjectionFP8(job.layout, scratch, bytes, [&](std::size_t offset, std::span<std::byte> destination) {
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
        return job.bind(owner, ordinal);
    };
    const ProjectionFP8Job job{{3, ProjectionFP8Role::QueryB}, ProjectionFP8Layout(heads * dim, rank), "main.query"};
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
    // Retain original sources and descriptors across both graph lifetimes.
    // The window packs HC, HCA borrows IQ tables for Q-A, and CSA reads
    // FP16 raw KV among otherwise BF16 normalized projections.
    std::unique_ptr<ll::TensorBase> nativeSource;
    std::optional<ll::test::GpuPreparedGemm> nativeWeight;
    if (general && !csa)
    {
        const auto &codebook = ll::test::quantizedVerifierFormat(hasPool ? "IQ2_XS" : "Q4_K");
        auto &target = hasPool ? ops.queryA : ops.mixes;
        nativeSource = ll::test::q8_all_formats::source(codebook, target.columns, hasPool ? hidden : copies * hidden);
        nativeWeight.emplace(ll::test::makeGpuPreparedGemm(nativeSource.get(), device, "dsv4.general.presum." + std::string(codebook.label)));
        ll::DeviceNativeQuantisedMatrixDesc desc{};
        ASSERT_TRUE(nativeWeight->kernel->inspectPreparedNativeQuantisedMatrixDesc(desc));
        ASSERT_EQ(desc.codebook_id, codebook.device_execution_codebook_id);
        target.weights = ll::cuda::NativeDecodeProjection{desc};
    }
    if (general && csa)
    {
        std::vector<std::uint16_t> fp16(kvWeight.count);
        for (auto &x : fp16) x = static_cast<std::uint16_t>((rng() & 0x8000u) | 0x2400u);
        stage(kvWeight, fp16);
        ops.rawKV.weights = Projection{Projection::Encoding::FP16, kvWeight.data, dim, hidden};
    }
    backend::PrefillIngressBinding source{.rows = rows, .operators = ops,
        .queryArithmetic = PrefillQueryArithmetic::CountedDenseTensorParallel, .fusedSparseQuery = transposed, .bf16Trunk = !exact,
        .splitPlanes = {ingressBank.data, ingressBank.count}};
    if (!exact) source.queryWeights[0] = prepareQuery(job);
    if (hasPool)
    {
        source.operators.compressor = backend::DecodeCompressorInputs{matrix(compressWeight, wide, hidden, compressed),
            matrix(scoreWeight, wide, hidden, scores)};
        const CompressorGeometry geometry{ratio, dim, poolRows, CompressedStream::Attention, 64};
        source.compressedAttention = backend::IngressCompactStateBinding{{extent, geometry, positions.data, compressed.data,
            scores.data, ape.data, carry.data, carryScores.data, kvGain.data, 1e-6f, rope, pool.data}, carry.data, carryScores.data};
    }
    // A small score slab forces reuse even on the first competitive chunk.
    // Initial zero keys force a tie at the cutoff. Later keys come from the
    // original compact-state writer, not a precomputed score fixture.
    const int slab = std::min(capacity, 8);
    const CompressorGeometry ix{4, indexDim, poolRows, CompressedStream::Indexer, 0,
        exact ? IndexerStorage::MXFP4 : IndexerStorage::HopperE4M3};
    const int ixRows = csa ? capacity : 0;
    DeviceBuffer<float> ixKV(ixRows * ix.projectionWidth()), ixGate(ixKV.count), ixWeights(ixRows * indexHeads),
        ixQuery(ixRows * indexHeads * indexDim), ixCarry(ix.stateRows() * ix.projectionWidth()), ixCarryScores(ixCarry.count),
        ixApe(ix.ratio * ix.projectionWidth()), ixScores(slab * poolRows);
    DeviceBuffer<int> selected(ixRows * top);
    DeviceBuffer<std::uint8_t> ixPool(poolRows * ix.entryBytes());
    DeviceBuffer<std::uint16_t> ixKVWeight(csa ? hidden * ix.projectionWidth() : 0), ixGateWeight(ixKVWeight.count),
        ixHeadWeight(csa ? hidden * indexHeads : 0), ixQueryWeight(csa ? indexHeads * indexDim * rank : 0);
    if (csa)
    {
        stage(ixApe, randomVector(ixApe.count, 723, 0.125f));
        for (auto *w : {&ixKVWeight, &ixGateWeight, &ixHeadWeight, &ixQueryWeight})
        {
            words.resize(w->count);
            for (auto &x : words) x = static_cast<std::uint16_t>((rng() & 0x8000u) | 0x3c80u);
            stage(*w, words);
        }
        if (!exact) source.queryWeights[1] = prepareQuery({{3, ProjectionFP8Role::IndexQueryB},
            ProjectionFP8Layout(indexHeads * indexDim, rank), "index.query"});
        source.indexerArithmetic = prefillIndexerArithmetic(family);
        source.operators.indexer = backend::DecodeIndexerInputs{
            {matrix(ixKVWeight, ix.projectionWidth(), hidden, ixKV), matrix(ixGateWeight, ix.projectionWidth(), hidden, ixGate)},
            matrix(ixHeadWeight, indexHeads, hidden, ixWeights), matrix(ixQueryWeight, indexHeads * indexDim, rank, ixQuery),
            {extent, indexHeads, indexDim, false, 1e-6f, nullptr, rope, false,
                exact ? ActivationQuant::HadamardFP4 : ActivationQuant::HadamardE4M3,
                positions.data, ixQuery.data}};
        source.compressedIndexer = backend::IngressCompactStateBinding{{extent, ix, positions.data, ixKV.data,
            ixGate.data, ixApe.data, ixCarry.data, ixCarryScores.data, kvGain.data, 1e-6f, rope, ixPool.data},
            ixCarry.data, ixCarryScores.data};
    }
    // A mapped cohort publishes two independent operands. Compare the fused
    // first HC write with a pre-added FP32 block on the separate graph.
    DeviceBuffer<float> priorShared(exact ? capacity * hidden : 0), priorRoutes(priorShared.count), priorSum(priorShared.count);
    if (exact)
    {
        auto shared = randomVector(priorShared.count, 730, 0.125f);
        const auto routes = randomVector(priorRoutes.count, 731, 0.0625f);
        stage(priorShared, shared);
        stage(priorRoutes, routes);
        for (std::size_t i = 0; i < shared.size(); ++i) shared[i] += routes[i];
        stage(priorSum, shared);
        source.priorFFN = backend::IngressFFN{
            {extent, copies, hidden, priorShared.data, factors.data, comb.data, trunk.data, trunk.data}, priorRoutes.data};
        auto bad = source;
        bad.priorFFN->routed = trunk.data;
        EXPECT_THROW((void)backend::PrefillIngressProgram::prepare(device, bad, generation, reserve), std::invalid_argument);
    }
    // A layer behind a tap layer of a DSpark target: the ingress completes the preceding FFN on the BF16 trunk, then publishes
    // the mean of the finished streams. Three tape layers; this one is the middle one, so both neighbours must stay untouched.
    constexpr int tapeKept = 100, tapeLayers = 3, tapeOrdinal = 1;
    constexpr float tapePoison = -41.f;
    ASSERT_TRUE(!priorTape || (!exact && !nativeWo && !peer_ && capacity == 256));
    DeviceBuffer<std::uint16_t> priorBlock(priorTape ? 2 * capacity * hidden : 0); // sized like an FP32 block: the seal checks that extent
    DeviceBuffer<float> tapeBank(priorTape ? tapeKept * tapeLayers * hidden + 2 : 0);
    std::vector<std::uint16_t> priorBlockInput(priorBlock.count);
    std::vector<float> tapedTrunkInput, tapedFactors, tapedComb;
    const auto widen16 = [](std::uint16_t w) { return std::bit_cast<float>(std::uint32_t(w) << 16); };
    if (priorTape)
    {
        const auto bf16 = [](float v) { return static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(v) >> 16); };
        const auto block = randomVector(std::size_t(capacity) * hidden, 741, 0.25f);
        for (std::size_t i = 0; i < block.size(); ++i) priorBlockInput[i] = bf16(block[i]);
        stage(priorBlock, priorBlockInput);
        // BF16 streams in the first half of every row; the row pitch stays four FP32 streams.
        tapedTrunkInput.assign(trunk.count, std::bit_cast<float>(0x42424242u));
        auto *const words = reinterpret_cast<std::uint16_t *>(tapedTrunkInput.data());
        for (int r = 0; r < capacity; ++r)
            for (int i = 0; i < copies * hidden; ++i) words[std::size_t(r) * 2 * copies * hidden + i] = bf16(trunkInput[std::size_t(r) * copies * hidden + i]);
        tapedFactors = randomVector(factors.count, 742, 0.75f);
        tapedComb = randomVector(comb.count, 743, 0.5f);
        source.priorFFN = backend::IngressFFN{
            {extent, copies, hidden, reinterpret_cast<float *>(priorBlock.data), factors.data, comb.data, trunk.data, trunk.data}};
        source.priorTape = backend::DSparkHCTape{{tapeBank.data + 1, tapeBank.count - 2}, tapeKept, tapeLayers, tapeOrdinal};
        auto bad = source;
        bad.priorTape->retainedRows = capacity + 1;
        EXPECT_THROW((void)backend::PrefillIngressProgram::prepare(device, bad, generation, reserve), std::invalid_argument);
        bad = source;
        bad.priorFFN.reset();
        EXPECT_THROW((void)backend::PrefillIngressProgram::prepare(device, bad, generation, reserve), std::invalid_argument);
    }
    const auto ingress = backend::PrefillIngressProgram::prepare(device, source, generation, reserve);
    const RawStoreArgs raw{extent, format, window, positions.data, rawKV.data, ring.data};
    const auto cut = std::make_shared<wo::FusedWoOutputCut>(wo::FusedWoOutputCut{
        {rows, raw, {attention.data, low.data, stripe.data, unsigned(groups), columns, unsigned(stripeK)},
            {stripe.data, high.data, partial.data, 1, hidden, unsigned(fullK)}, planes.data, !fp32Sum},
        FusedWoAOperandLayout::bind(capacity, heads, dim, groups, stripeK, attention.count * sizeof(float)),
        reinterpret_cast<std::uint16_t *>(attention.data)});
    backend::NativeAttentionBinding binding{.rows = rows,
        .attention = {extent, heads, format, window, hasPool ? ratio : 0, csa ? top : 0,
            csa ? CompressedAccess::Selected : hasPool ? CompressedAccess::All : CompressedAccess::None,
            1.f / std::sqrt(float(dim)), rope, positions.data, qB.data, rawKV.data, ring.data,
            hasPool ? pool.data : nullptr, csa ? selected.data : nullptr, sinks.data, attention.data},
        .raw = raw, .phase = backend::NativeAttentionPhase::CountedTensorParallelPrefill, .fusedWo = cut,
        .sparseImage = transposed ? SparseQueryImage::TransposedBF16 : SparseQueryImage::FloatHeads,
        .joinedIngress = variable ? Contract::HopperVariable : general ? Contract::HopperGeneral : exact ? Contract::Exact :
            terminal ? Contract::GroupedTerminal : Contract::GroupedInterior};
    if (hasPool || transposedWindow)
        binding.decoded = backend::NativeDecodedKVBinding{decoded.data, hasPool ? decodedLayout : PrefillDecodedKVLayout(dim, 0, window, capacity)};
    // The oracle and the joined grid consume the very same archive weights.
    // Keep every IQ owner and physical packet bank live through the last replay.
    backend::AttentionOutputPartialBinding output{
        .lowRank = {extent, groups, columns, stripeK, WeightFormat::BF16, low.data, attention.data, stripe.data},
        .outputWeights = Projection{Projection::Encoding::BF16, high.data, hidden, fullK},
        .partial = {partial.data, partial.count}, .columns = hidden, .raw = raw};
    DeviceBuffer<std::uint8_t> lowQ8(pipelined ? low.count / 32u * 34u : 0u);
    DeviceBuffer<float> lowFloat(nativeWo && !pipelined && !hasPool ? low.count : 0u);
    DeviceBuffer<float> highFloat(nativeWo && pipelined && csa ? high.count : 0u);
    DeviceBuffer<std::int8_t> woCodes(nativeWo && hasPool && !csa ? stripe.count : 0u);
    DeviceBuffer<float> woScales(woCodes.count / 32u);
    std::unique_ptr<ll::TensorBase> woSource;
    std::optional<ll::test::GpuPreparedGemm> woWeight;
    if (!nativeWo) output.splitPlanes = {planes.data, planes.count};
    else
    {
        if (pipelined)
        {
            std::vector<std::uint8_t> bytes(lowQ8.count);
            for (std::size_t offset = 0; offset < bytes.size(); offset += 34)
            {
                bytes[offset + 1] = 0x14; // FP16 2^-10, with independent signed digits.
                for (int j = 2; j < 34; ++j) bytes[offset + j] = static_cast<std::uint8_t>(int(rng() % 33) - 16);
            }
            stage(lowQ8, bytes);
            output.lowRank.format = WeightFormat::Q8_0;
            output.lowRank.weight = lowQ8.data;
        }
        else if (!hasPool)
        {
            stage(lowFloat, randomVector(lowFloat.count, 764, 0.015625f));
            output.lowRank.format = WeightFormat::FP32;
            output.lowRank.weight = lowFloat.data;
        }
        if (hasPool && !csa)
        {
            const auto &formatCase = ll::test::quantizedVerifierFormat("IQ3_S");
            woSource = ll::test::q8_all_formats::source(formatCase, hidden, fullK);
            woWeight.emplace(ll::test::makeGpuPreparedGemm(woSource.get(), device, "dsv4.native.wo_b"));
            ll::DeviceNativeQuantisedMatrixDesc desc{};
            ASSERT_TRUE(woWeight->kernel->inspectPreparedNativeQuantisedMatrixDesc(desc));
            ASSERT_EQ(desc.codebook_id, formatCase.device_execution_codebook_id);
            output.outputWeights = ll::cuda::NativeDecodeProjection{desc};
            output.codes = {woCodes.data, woCodes.count};
            output.scales = {woScales.data, woScales.count};
        }
        else if (csa && pipelined)
        {
            stage(highFloat, randomVector(highFloat.count, 765, 0.015625f));
            output.outputWeights = Projection{Projection::Encoding::FP32, highFloat.data, hidden, fullK};
        }
        else if (csa)
        {
            std::vector<std::uint16_t> fp16(high.count);
            for (auto &x : fp16) x = static_cast<std::uint16_t>((rng() & 0x8000u) | 0x2400u);
            stage(high, fp16);
            output.outputWeights = Projection{Projection::Encoding::FP16, high.data, hidden, fullK};
        }
        binding.fusedWo.reset();
        binding.originalWo = &output;
        binding.joinedIngress = !exact ? Contract::HopperNativeGrouped :
            general ? Contract::HopperNativeGeneral : Contract::HopperNativeHot;
    }
    if (csa)
    {
        binding.indexer = IndexerTopKArgs{extent, indexHeads, {indexDim, ix.indexerStorage}, ratio, top, poolRows,
            slab, positions.data, ixQuery.data, ixWeights.data, 1.f / std::sqrt(float(indexHeads * indexDim)),
            ixPool.data, ixScores.data, selected.data};
        binding.indexerArithmetic = source.indexerArithmetic;
        binding.queryImage = exact ? IndexQueryImage::FloatHeads : IndexQueryImage::SwizzledE4M3;
        auto bad = binding;
        bad.indexer->stripeRank = 1;
        EXPECT_THROW((void)backend::NativeAttentionProgram::prepare(device, bad, generation, reserve), std::invalid_argument);
        bad = binding;
        bad.attention.rankMajor = reinterpret_cast<std::int32_t *>(ixQuery.data);
        EXPECT_THROW((void)backend::NativeAttentionProgram::prepare(device, bad, generation, reserve), std::invalid_argument);
        bad = binding;
        bad.attention.stripeDegree = 2;
        EXPECT_THROW((void)backend::NativeAttentionProgram::prepare(device, bad, generation, reserve), std::invalid_argument);
        bad.indexer->stripeDegree = 2;
        bad.exchange = ll::PeerPushPrefixBinding{};
        EXPECT_THROW((void)backend::NativeAttentionProgram::prepare(device, bad, generation, reserve), std::invalid_argument);
    }
    {
        auto wrongSum = std::make_shared<wo::FusedWoOutputCut>(*cut);
        wrongSum->projection.bf16Sum = fp32Sum;
        auto bad = binding;
        bad.fusedWo = wrongSum;
        EXPECT_THROW((void)backend::NativeAttentionProgram::prepare(device, bad, generation, reserve), std::invalid_argument);
    }
    auto original = binding; // Each oracle scores every row, never consuming the peer image.
    DeviceBuffer<unsigned long long> traffic(2);
    if (peer_)
    {
        ASSERT_TRUE(csa);
        ll::PeerPushBinding peer{};
        ASSERT_TRUE(peer_->tp.exportPeerPushBinding(peer_->participant, peer));
        ASSERT_EQ(peer.rank, peer_->participant);
        ASSERT_EQ(peer.layout.participants, 2);
        ASSERT_GE(peer.layout.blocks, 64u);
        binding.indexer->stripeRank = peer.rank;
        binding.indexer->stripeDegree = binding.attention.stripeDegree = peer.layout.participants;
        auto *receive = reinterpret_cast<std::int32_t *>(ixQuery.data);
        binding.attention.rankMajor = receive;
        binding.exchange = ll::PeerPushPrefixBinding{peer, receive, traffic.data, traffic.data + 1};
        auto bad = binding;
        bad.indexer->stripeRank ^= 1u;
        EXPECT_THROW((void)backend::NativeAttentionProgram::prepare(device, bad, generation, reserve), std::invalid_argument);
        bad = binding;
        bad.exchange->rankMajor = selected.data;
        EXPECT_THROW((void)backend::NativeAttentionProgram::prepare(device, bad, generation, reserve), std::invalid_argument);
    }
    binding.visit = {visits.data + GridVisit::offset(GridPhase::Prefill), 0, 1};
    const auto native = backend::NativeAttentionProgram::prepare(device, binding, generation, reserve);
    const auto woCut = nativeWo && !exact ? Grid::WoCut::JoinedNativeGrouped :
        nativeWo ? (general ? Grid::WoCut::JoinedNativeGeneral : Grid::WoCut::JoinedNativeHot) :
        variable ? Grid::WoCut::JoinedHopperVariable : general ? Grid::WoCut::JoinedHopperGeneral :
        exact ? (hasPool ? Grid::WoCut::JoinedExactDecoded : Grid::WoCut::JoinedExactWindow) :
        terminal ? (hasPool ? Grid::WoCut::JoinedDecoded : Grid::WoCut::JoinedTerminalWindow) :
        hasPool && !transposed ? Grid::WoCut::JoinedInteriorDecoded :
        csa ? Grid::IndexedCohort{64, 8, 2, capacity, poolRows, slab, bool(peer_)}.cut() :
        transposedWindow ? Grid::WoCut::JoinedTransposedWindow :
        transposed ? Grid::WoCut::JoinedTransposed : Grid::WoCut::JoinedWindow;
    Grid grid(device, rows, positions.data, csa, woCut, family, binding.queryImage);
    ASSERT_EQ(grid.exchangesShortlist(), bool(peer_));
    using Role = Grid::Role;
    grid.bind(post, stream_, generation);
    grid.bind(ingress, stream_, generation);
    grid.bind(native, stream_, generation);
    EXPECT_THROW(grid.record(Role::Ingress, stream_, generation), std::logic_error);
    EXPECT_THROW(grid.record(Role::Attention, stream_, generation + 1), std::invalid_argument);
    EXPECT_THROW(native.record(stream_, generation), std::logic_error);
    ll::CUDAGraphCapture joined(stream_, ordinal), separate(stream_, ordinal), separatePost(stream_, ordinal);
    const bool fullReference = csa || fp32Sum || (hasPool && !transposed);
    if (fullReference)
    {
        // Independent CSA reference: query-major 16-row IMMA or 8-row FP8,
        // never the joined transposed IMMA or two-warpgroup score body.
        original.joinedIngress.reset();
        original.originalWo = nullptr;
        original.fusedWo.reset();
        // With a packed sum the sparse reader and Wo run below as a launch of their own. Of this
        // program only the shortlist counts then: its FP32 attention output is overwritten.
        original.sparseImage = SparseQueryImage::FloatHeads;
        std::optional<backend::NativeAttentionProgram> split;
        if (fp32Sum || csa) split = backend::NativeAttentionProgram::prepare(device, original, generation, reserve);
        auto prior = ingress;
        if (exact)
        {
            auto splitSource = source;
            splitSource.priorFFN->write.block = priorSum.data;
            splitSource.priorFFN->routed = nullptr;
            prior = backend::PrefillIngressProgram::prepare(device, splitSource, generation, reserve);
        }
        // Standalone projection reads each original FP32 intermediate.
        std::optional<backend::PrefillAttentionPartialProgram> projection;
        if (fp32Sum)
            projection = backend::PrefillAttentionPartialProgram::prepare(device, rows, output,
                PrefillWoPlacement::LocalTensorParallel, generation, reserve);
        ASSERT_TRUE(separate.beginCapture());
        backend::test::StandaloneIngress::prepare(prior, reserve).record(stream_, generation);
        if (split) split->record(stream_, generation);
        if (projection) projection->record(stream_, generation);
        if (fp32Sum) oraclePost.record(stream_, generation);
        ASSERT_TRUE(separate.endCapture());
        if (!fp32Sum)
        {
            ASSERT_TRUE(separatePost.beginCapture());
            oraclePost.record(stream_, generation);
            ASSERT_TRUE(separatePost.endCapture());
            ASSERT_TRUE(separatePost.instantiate());
            ASSERT_EQ(separatePost.loweredLiveLaunchSiteCount(), 1u);
        }
        // Recording only retains definitions. No executable owns update bindings yet.
        EXPECT_EQ(separate.loweredLiveLaunchSiteCount(), 0u);
    }
    else
    {
        ASSERT_TRUE(separate.beginCapture());
        backend::test::StandaloneIngress::prepare(ingress, reserve).record(stream_, generation);
        ASSERT_TRUE(separate.endCapture());
    }
    ASSERT_TRUE(separate.instantiate());
    // With an FP32 sum: ingress, optional selection, attention, projection and post.
    // Otherwise ingress and optional selection; the reader with its Wo is submitted directly.
    ASSERT_EQ(separate.loweredLiveLaunchSiteCount(), fp32Sum ? 4u + unsigned(csa) : 1u + 2u * unsigned(csa));
    ASSERT_TRUE(joined.beginCapture());
    grid.record(Role::Attention, stream_, generation);
    grid.record(Role::Post, stream_, generation);
    ASSERT_TRUE(joined.endCapture());
    ASSERT_TRUE(joined.instantiate());
    EXPECT_EQ(joined.loweredLiveLaunchSiteCount(), 2u);
    // Reuse the same epoch lanes with both the LL64 and bulk FP32 protocols.
    // In-band tags must never consume stale ID packets from the previous use.
    constexpr int small = 4096, bulk = 64 * 512, sumWords = small + bulk;
    DeviceBuffer<float> addend(peer_ ? sumWords : 0), sum(addend.count);
    std::optional<ll::CUDAGraphCapture> reduction;
    if (peer_)
    {
        reduction.emplace(stream_, ordinal);
        ASSERT_TRUE(reduction->beginCapture());
        ASSERT_TRUE(ll::launchCUDAPeerPushFP32(binding.exchange->binding, addend.data, sum.data, nullptr,
            1, small, nullptr, nullptr, stream_));
        ASSERT_TRUE(ll::launchCUDAPeerPushFP32(binding.exchange->binding, addend.data + small, sum.data + small, nullptr,
            1, bulk, nullptr, nullptr, stream_));
        ASSERT_TRUE(reduction->endCapture());
        ASSERT_TRUE(reduction->instantiate());
    }
    // The standalone reader has its own slab and live sparse grid. No production row replay.
    const bool decodedReader = binding.decoded.has_value();
    const auto *entry = fp32Sum ? nullptr : wo::standaloneFusedWoEntry(transposed ? wo::FusedWoMember::Transposed :
        decodedReader ? wo::FusedWoMember::Decoded : wo::FusedWoMember::Window);
    const unsigned resident = 2u * (hardware.multiProcessorCount - reserve.reserved_processors);
    const unsigned headTiles = transposed ? 1u : unsigned(heads + kDeepSeekV4SparseAttentionHeadTile - 1) / kDeepSeekV4SparseAttentionHeadTile;
    using Scratch = wo::FusedWoArguments::SparseScratch;
    wo::FusedWoArguments args{original.attention, decodedReader ? Scratch{.decoded = *binding.decoded} : Scratch{.window = {}}, cut->projection,
        cut->stripeLayout, cut->stripeActivation, resident};
    auto maps = wo::bindFusedDescriptors(cut->projection, cut->stripeActivation,
        transposed ? binding.decoded->operandImage : nullptr, transposed ? binding.decoded->layout.totalRows() : 0u);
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
        if (nativeWo) { append(attention); append(stripe); }
        if (woCodes.count) { append(woCodes); append(woScales); }
        if (fullReference && !exact) append(postTrunk);
        if (csa) { append(ixPool); append(ixCarry); append(ixCarryScores); }
        // Check every residual slab word, including scores that did not win
        // and untouched cells after a smaller pass reuses the same storage.
        if (exact && csa) { append(ixQuery); append(ixScores); }
        return out;
    };
    std::vector<std::vector<std::uint8_t>> reference;
    std::vector<std::vector<int>> referenceIDs;
    for (int pass = 0; pass < 3; ++pass)
    {
        for (auto *b : {&carry, &carryScores, &factors, &comb, &partial}) stage(*b, std::vector<float>(b->count));
        if (exact) stage(factors, std::vector<float>(factors.count, 0.375f));
        for (auto *b : {&ring, &pool}) stage(*b, std::vector<std::uint8_t>(b->count));
        if (csa)
        {
            stage(selected, std::vector<int>(selected.count, -7));
            stage(ixQuery, std::vector<float>(ixQuery.count, -7.f));
            if (exact) stage(ixScores, std::vector<float>(ixScores.count, -13.f));
            stage(ixPool, std::vector<std::uint8_t>(ixPool.count));
            for (auto *b : {&ixCarry, &ixCarryScores}) stage(*b, std::vector<float>(b->count));
        }
        // A short HCA replay must cross an actual R128 carry boundary.
        unsigned first = csa ? 4u * (top - 1) : shortBucket && (nativeWo || variable) && hasPool ? 124u : 0u, index = 0;
        std::vector<int> previousIDs(selected.count, -7);
        // A short split bucket has no physical M64 suffix. Only this member
        // leaves the upper half of the FP32 attention backing untouched.
        if (nativeWo || (shortBucket && pass)) stage(attention, std::vector<float>(attention.count, -29.f));
        if (nativeWo) stage(stripe, std::vector<float>(stripe.count, -31.f));
        if (woCodes.count)
        {
            stage(woCodes, std::vector<std::int8_t>(woCodes.count, -53));
            stage(woScales, std::vector<float>(woScales.count, -37.f));
        }
        const auto counts = shortBucket ? std::vector<unsigned>{physical, 1, 0, physical, 1, physical} :
                            csa ? std::vector<unsigned>{3, 137, 0, 256, 127, 0, 1, 2, 3, 4, 5, 6, 7, 129, 63, 256}
                                : std::vector<unsigned>{256, 127, 0, 1, 129, 63, 256};
        for (unsigned count : counts)
        {
            SCOPED_TRACE(::testing::Message() << "pass=" << pass << " first=" << first << " count=" << count);
            std::vector<int> pos(capacity, -1);
            std::iota(pos.begin(), pos.begin() + count, int(first));
            stage(positions, pos);
            stage(live, std::vector<int>{int(count)});
            stage(visits, std::vector<int>(visits.count));
            stage(trunk, priorTape ? tapedTrunkInput : trunkInput);
            if (priorTape)
            {
                // The coefficients of the preceding layer. This launch reads them first and then overwrites them with its own.
                stage(factors, tapedFactors);
                stage(comb, tapedComb);
                stage(tapeBank, std::vector<float>(tapeBank.count, tapePoison));
            }
            // Reset the independent in-place HC input before each launch. In
            // particular, a terminal FP32 result is not another BF16 input.
            if (!exact) CUDA_OK(cudaMemsetAsync(postTrunk.data, 0, postTrunk.count * sizeof(float), stream_));
            if (!pass)
            {
                ASSERT_TRUE(separate.launch());
                const auto blocks = decodedReader
                    ? prefillDecodedKVGrid(prefillDecodedKVWork(first, count, hasPool ? ratio : 0, window), headTiles, 8, resident)
                    : std::min(resident, count * headTiles);
                if (!fp32Sum && blocks) CUDA_OK(cudaLaunchCooperativeKernel(entry, dim3(blocks), dim3(256), params, wo::kFusedWoDynamicShared, stream_));
                if (fullReference && !fp32Sum) ASSERT_TRUE(separatePost.launch());
            }
            else if (peer_)
            {
                stage(traffic, std::vector<unsigned long long>(2));
                stage(addend, std::vector<float>(sumWords, float(index + 1 + ordinal)));
                peer_->ready.arrive_and_wait();
                ASSERT_FALSE(peer_->tp.isAbortRequested());
                // Signal before unwinding any graphs or device buffers: the
                // other stream may already be polling an unissued packet.
                try
                {
                    if (!joined.launch() || !reduction->launch())
                        throw std::runtime_error("Failed to submit both retained graphs");
                }
                catch (...)
                {
                    peer_->tp.requestAbort();
                    throw;
                }
            }
            else ASSERT_TRUE(joined.launch());
            const auto drained = cudaStreamSynchronize(stream_);
            if (peer_ && drained != cudaSuccess) peer_->tp.requestAbort();
            CUDA_OK(drained);
            observedGrids(visits, GridPhase::Prefill, pass ? count : 0);
            if (peer_ && pass)
            {
                const auto sums = download(sum);
                ASSERT_TRUE(std::all_of(sums.begin(), sums.end(), [index](float x) { return x == float(2 * index + 3); }));
                // Independent TP2 oracle: skip all-fit rows, alternate complete
                // M64 groups and retain the incomplete pair on both participants.
                const unsigned skip = first < 2051 ? std::min(count, 2051u - first) : 0;
                const unsigned sent = (count - skip) / 128u * 64u;
                const auto counters = download(traffic);
                ASSERT_EQ(counters[0], sent * top * sizeof(int));
                ASSERT_EQ(counters[1], sent / 2 * sizeof(std::uint64_t));
                auto ids = download(selected);
                const auto liveWords = (count - skip - sent) * top;
                ASSERT_TRUE(std::equal(ids.begin() + liveWords, ids.end(), previousIDs.begin() + liveWords));
                const auto received = download(ixQuery);
                const auto &expected = referenceIDs.at(index);
                for (unsigned r = skip; r < count; ++r)
                {
                    const unsigned offset = r - skip;
                    const auto *gold = expected.data() + r * top;
                    if (offset < 2 * sent)
                    {
                        const unsigned sender = (offset / 64) % 2, local = (offset / 128) * 64 + offset % 64;
                        const auto *word = received.data() + (sender * (capacity / 2) + local) * top;
                        ASSERT_EQ(std::memcmp(word, gold, top * sizeof(int)), 0) << r;
                        if (sender != static_cast<unsigned>(ordinal)) continue;
                        ASSERT_TRUE(std::equal(gold, gold + top, ids.data() + local * top)) << r;
                    }
                    else ASSERT_TRUE(std::equal(gold, gold + top, ids.data() + (offset - sent) * top)) << r;
                }
                previousIDs.swap(ids);
            }
            else if (csa)
            {
                // Both the all-fit first chunk and the mixed second chunk
                // leave their private all-fit query slots poisoned. Selection
                // must still publish the same row-major IDs as the full oracle.
                if (pass && !exact && first < 2051u)
                {
                    const auto query = download(ixQuery);
                    const auto skip = std::min(count, 2051u - first);
                    const auto end = query.begin() + std::size_t(skip) * indexHeads * indexDim;
                    ASSERT_TRUE(std::all_of(query.begin(), end, [](float v) { return v == -7.f; }));
                    if (skip < count)
                        ASSERT_TRUE(std::any_of(end, end + indexHeads * indexDim, [](float v) { return v != -7.f; }));
                }
                // The first top-1 keys are equal. Their selected subset must be
                // a prefix, regardless of the signs of the later scores.
                const auto ids = download(selected);
                if (!pass) referenceIDs.push_back(ids);
                else ASSERT_TRUE(ids == referenceIDs.at(index));
                for (unsigned r = 0; r < count; ++r)
                {
                    const int visible = static_cast<int>((first + r + 1) / 4);
                    const auto *row = ids.data() + r * top;
                    for (int k = 0; k < top; ++k)
                    {
                        if (k >= visible) { ASSERT_EQ(row[k], -1); continue; }
                        ASSERT_GE(row[k], 0);
                        ASSERT_LT(row[k], visible);
                        if (k) ASSERT_GT(row[k], row[k - 1]);
                        if (row[k] < top - 1 || visible <= top) ASSERT_EQ(row[k], k);
                    }
                }
            }
            if (shortBucket && pass && !nativeWo)
            {
                const auto backing = download(attention);
                ASSERT_TRUE(std::all_of(backing.begin() + backing.size() / 2, backing.end(),
                    [](float x) { return x == -29.f; }));
            }
            if (priorTape)
            {
                // Host model of the HC write: per stream post * block, then the four old streams added by FMA in stream order,
                // rounded once to BF16 (nearest, ties to even). Then the tape: finished streams widened, added in stream order, / 4.
                const auto now = download(trunk);
                const auto tape = download(tapeBank);
                const auto *const got = reinterpret_cast<const std::uint16_t *>(now.data());
                const auto *const old = reinterpret_cast<const std::uint16_t *>(tapedTrunkInput.data());
                const std::size_t pitch = std::size_t(2) * copies * hidden;
                const unsigned skip = count > unsigned(tapeKept) ? count - unsigned(tapeKept) : 0u;
                std::vector<float> expected(tapeBank.count, tapePoison);
                std::size_t wrongTrunk = 0;
                for (unsigned r = 0; r < physical; ++r)
                    for (int c = 0; c < hidden; ++c)
                    {
                        std::uint16_t want[copies];
                        for (int k = 0; k < copies; ++k) want[k] = old[r * pitch + std::size_t(k) * hidden + c];
                        if (r < count)
                        {
                            const float block = widen16(priorBlockInput[std::size_t(r) * hidden + c]);
                            for (int k = 0; k < copies; ++k)
                            {
                                float y = tapedFactors[std::size_t(r) * copies + k] * block;
                                for (int j = 0; j < copies; ++j)
                                    y = std::fmaf(tapedComb[std::size_t(r) * copies * copies + j * copies + k], widen16(old[r * pitch + std::size_t(j) * hidden + c]), y);
                                const auto bits = std::bit_cast<std::uint32_t>(y);
                                want[k] = static_cast<std::uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
                            }
                        }
                        for (int k = 0; k < copies; ++k) wrongTrunk += got[r * pitch + std::size_t(k) * hidden + c] != want[k];
                        if (r >= skip && r < count)
                        {
                            float sum = widen16(want[0]);
                            for (int k = 1; k < copies; ++k) sum += widen16(want[k]);
                            expected[1 + (std::size_t(r - skip) * tapeLayers + tapeOrdinal) * hidden + c] = sum / 4.0f;
                        }
                    }
                ASSERT_EQ(wrongTrunk, 0u) << "BF16 trunk after the HC write of the preceding FFN";
                // The second half of every row is not part of a BF16 trunk.
                for (unsigned r = 0; r < physical; ++r)
                    ASSERT_EQ(std::memcmp(got + r * pitch + pitch / 2, old + r * pitch + pitch / 2, pitch), 0) << r;
                ASSERT_EQ(std::memcmp(tape.data(), expected.data(), tape.size() * sizeof(float)), 0)
                    << "DSpark tape: kept rows " << (count - skip) << " of " << count;
            }
            if (transposedWindow && !first && count == physical)
            {
                // Independent host reference in FP64: rows below and beyond a full window, every head. The inverse rotation keeps the
                // norm of a channel pair, so the rotary half is compared by pair norms.
                const auto q = download(qB), kv = download(rawKV), sink = download(sinks), got = download(attention);
                const auto *const codes = reinterpret_cast<const std::uint16_t *>(got.data());
                const int nope = dim - rope.ropeDim;
                double error = 0, norm = 0;
                for (const int r : {0, 1, 63, 64, 126, 127, 128, 129, 200, capacity - 1})
                    for (int h = 0; h < heads; ++h)
                    {
                        const auto *const query = reinterpret_cast<const std::uint16_t *>(q.data() + (std::size_t(r) * heads + h) * dim);
                        const int from = std::max(0, r - window + 1);
                        std::vector<double> score;
                        double peak = sink[h];
                        for (int k = from; k <= r; ++k)
                        {
                            double s = 0;
                            for (int d = 0; d < dim; ++d) s += double(widen16(query[d])) * kv[std::size_t(k) * dim + d];
                            score.push_back(s / std::sqrt(double(dim)));
                            peak = std::max(peak, score.back());
                        }
                        double total = std::exp(sink[h] - peak);
                        for (double s : score) total += std::exp(s - peak);
                        std::vector<double> want(dim);
                        for (int k = from; k <= r; ++k)
                            for (int d = 0; d < dim; ++d) want[d] += std::exp(score[k - from] - peak) / total * kv[std::size_t(k) * dim + d];
                        const auto *const out = codes + (std::size_t(h / 8) * capacity + r) * stripeK + std::size_t(h % 8) * dim;
                        const auto add = [&](double x, double y) { error += (x - y) * (x - y); norm += y * y; };
                        for (int d = 0; d < nope; ++d) add(widen16(out[d]), want[d]);
                        for (int d = nope; d < dim; d += 2)
                            add(std::hypot(double(widen16(out[d])), double(widen16(out[d + 1]))), std::hypot(want[d], want[d + 1]));
                    }
                ASSERT_GT(norm, 0.0);
                EXPECT_LT(std::sqrt(error / norm), 0.01) << "window attention against the host reference";
                RecordProperty(pass ? "joined_window_error" : "standalone_window_error", std::to_string(std::sqrt(error / norm)));
            }
            auto image = snapshot();
            if (!pass)
            {
                if (count) ASSERT_TRUE(std::any_of(image.begin(), image.begin() + count * hidden * (fp32Sum ? 4 : 2),
                    [](auto b) { return b != 0; }));
                if (fp32Sum)
                {
                    const auto words = download(partial);
                    ASSERT_TRUE(std::all_of(words.begin(), words.begin() + count * hidden, [](float x) { return std::isfinite(x); }));
                }
                reference.emplace_back(std::move(image));
            }
            else ASSERT_TRUE(reference.at(index) == image) << "Wo partial, raw ring, compressor or HC state changed";
            ++index;
            first += count;
        }
    }
    if (!peer_ && !priorTape)
    {
        // The same pieces for one request of a serving session: raw window and carry in a bank of seats, compressed rows and keys in scattered pages.
        constexpr unsigned seats = 3, pageTokens = 256, mine = 1;
        const unsigned pagesPerRequest = (unsigned(poolRows) * unsigned(hasPool ? ratio : 4) + pageTokens - 1u) / pageTokens;
        const unsigned perPage = hasPool ? pageTokens / unsigned(ratio) : 1u;
        const std::size_t kvBytes = format.entryBytes(), keyBytes = ix.entryBytes();
        const std::size_t keysAt = (perPage * kvBytes + 255u) / 256u * 256u, frameBytes = keysAt + (perPage * keyBytes + 255u) / 256u * 256u;
        const std::size_t frameCount = std::size_t(seats) * pagesPerRequest;
        using ll::serving_pages::PageEntry;
        std::vector<PageEntry> table(frameCount);
        std::vector<unsigned> order(frameCount);
        std::iota(order.begin(), order.end(), 0u);
        std::shuffle(order.begin(), order.end(), std::mt19937(97));
        for (std::size_t i = 0; i < frameCount; ++i) table[i] = PageEntry::make(ll::serving_pages::PagePlace::Resident, order[i]);
        DeviceBuffer<PageEntry> pageTable(frameCount);
        DeviceBuffer<std::uint32_t> seatWord(1);
        DeviceBuffer<std::uint8_t> frames(hasPool ? frameCount * frameBytes : 0), rings(seats * ring.count);
        DeviceBuffer<float> carries(seats * carry.count), carriesScores(carries.count), ixCarries(csa ? seats * ixCarry.count : 0), ixCarriesScores(ixCarries.count);
        stage(pageTable, table);
        stage(seatWord, std::vector<std::uint32_t>{mine});
        const auto entriesAt = [&](std::size_t section, std::size_t bytes) {
            return hasPool ? PagedEntries::of(frames.data, section, frameBytes, pageTable.data, pagesPerRequest, std::uint32_t(bytes), pageTokens, unsigned(ratio)) : PagedEntries{};
        };
        const PieceSeat ofKV{seatWord.data, entriesAt(0, kvBytes)}, ofKeys{seatWord.data, csa ? entriesAt(keysAt, keyBytes) : PagedEntries{}}, ofRing{seatWord.data, {}};
        auto pagedSource = source;
        const auto rebind = [](backend::IngressCompactStateBinding &s, float *kv, float *score, const PieceSeat &seat) {
            s.pool.stateKV = s.stateKV = kv;
            s.pool.stateScore = s.stateScore = score;
            s.pool.pool = seat.entries.section;
            s.pool.paged = seat;
        };
        if (hasPool) rebind(*pagedSource.compressedAttention, carries.data, carriesScores.data, ofKV);
        if (csa) rebind(*pagedSource.compressedIndexer, ixCarries.data, ixCarriesScores.data, ofKeys);
        auto pagedBinding = binding;
        auto pagedRaw = raw;
        pagedRaw.ring = rings.data;
        pagedRaw.paged = ofRing;
        pagedBinding.raw = pagedRaw;
        pagedBinding.attention.rawRing = rings.data;
        pagedBinding.attention.pool = hasPool ? ofKV.entries.section : nullptr;
        pagedBinding.attention.paged = hasPool ? ofKV : ofRing;
        if (csa) { pagedBinding.indexer->pool = ofKeys.entries.section; pagedBinding.indexer->paged = ofKeys; }
        auto pagedOutput = output;
        pagedOutput.raw = pagedRaw;
        if (pagedBinding.originalWo) pagedBinding.originalWo = &pagedOutput;
        if (pagedBinding.fusedWo)
        {
            auto fused = *cut;
            fused.projection.raw = pagedRaw;
            pagedBinding.fusedWo = std::make_shared<wo::FusedWoOutputCut>(fused);
        }
        const auto pagedIngress = backend::PrefillIngressProgram::prepare(device, pagedSource, generation, reserve);
        const auto pagedNative = backend::NativeAttentionProgram::prepare(device, pagedBinding, generation, reserve);
        Grid pagedGrid(device, rows, positions.data, csa, woCut, family, binding.queryImage);
        pagedGrid.bind(post, stream_, generation);
        pagedGrid.bind(pagedIngress, stream_, generation);
        pagedGrid.bind(pagedNative, stream_, generation);
        {
            // Attention and raw window of different requests.
            auto bad = pagedBinding;
            bad.attention.paged.seat = seatWord.data + 1;
            EXPECT_THROW((void)backend::NativeAttentionProgram::prepare(device, bad, generation, reserve), std::invalid_argument);
        }
        ll::CUDAGraphCapture served(stream_, ordinal);
        ASSERT_TRUE(served.beginCapture());
        pagedGrid.record(Role::Attention, stream_, generation); // It sizes both kernels of the layer, so both are in the graph.
        pagedGrid.record(Role::Post, stream_, generation);
        ASSERT_TRUE(served.endCapture());
        ASSERT_TRUE(served.instantiate());
        // One state for every seat; only that of this request may change.
        std::mt19937 bytes(211);
        const auto dirty = [&](const auto &buffer) { std::vector<std::uint8_t> v(buffer.count); for (auto &b : v) b = std::uint8_t(bytes() & 0x3fu); return v; };
        auto ringsNow = dirty(rings), framesNow = dirty(frames);
        std::array<std::vector<float>, 4> carriesNow;
        const std::array<DeviceBuffer<float> *, 4> banks{&carries, &carriesScores, &ixCarries, &ixCarriesScores}, single{&carry, &carryScores, &ixCarry, &ixCarryScores};
        for (std::size_t i = 0; i < 4; ++i) carriesNow[i] = randomVector(banks[i]->count, 311 + int(i), 0.125f);
        const auto place = [&](unsigned k, std::size_t section, std::size_t size) {
            return framesNow.begin() + std::ptrdiff_t(table[mine * pagesPerRequest + k / perPage].index() * frameBytes + section + k % perPage * size);
        };
        const auto fromSession = [&] {
            const auto cutOut = [](const auto &all, std::size_t each) {
                using V = std::decay_t<decltype(all)>;
                return V(all.begin() + std::ptrdiff_t(mine * each), all.begin() + std::ptrdiff_t((mine + 1) * each));
            };
            stage(ring, cutOut(ringsNow, ring.count));
            for (std::size_t i = 0; i < 4; ++i) if (banks[i]->count) stage(*single[i], cutOut(carriesNow[i], single[i]->count));
            std::vector<std::uint8_t> whole(pool.count), keys(ixPool.count);
            for (unsigned k = 0; hasPool && k < unsigned(poolRows); ++k)
            {
                std::copy_n(place(k, 0, kvBytes), kvBytes, whole.begin() + std::ptrdiff_t(k * kvBytes));
                if (csa) std::copy_n(place(k, keysAt, keyBytes), keyBytes, keys.begin() + std::ptrdiff_t(k * keyBytes));
            }
            if (hasPool) stage(pool, whole);
            if (csa) stage(ixPool, keys);
        };
        /** Put the state of the contiguous run where the session keeps it. */
        const auto toSession = [&] {
            const auto put = [](auto &all, const auto &one) { std::ranges::copy(one, all.begin() + std::ptrdiff_t(mine * one.size())); };
            put(ringsNow, download(ring));
            for (std::size_t i = 0; i < 4; ++i) if (banks[i]->count) put(carriesNow[i], download(*single[i]));
            const auto whole = hasPool ? download(pool) : std::vector<std::uint8_t>{}, keys = csa ? download(ixPool) : std::vector<std::uint8_t>{};
            for (unsigned k = 0; hasPool && k < unsigned(poolRows); ++k)
            {
                std::copy_n(whole.begin() + std::ptrdiff_t(k * kvBytes), kvBytes, place(k, 0, kvBytes));
                if (csa) std::copy_n(keys.begin() + std::ptrdiff_t(k * keyBytes), keyBytes, place(k, keysAt, keyBytes));
            }
        };
        const auto results = [&] {
            // The shortlist and the scores behind the live rows keep what an earlier launch left.
            return std::tuple{download(partial), download(trunk), download(factors), download(comb), csa ? download(selected) : std::vector<int>{}};
        };
        ll::CUDAGraphCapture contiguous(stream_, ordinal);
        ASSERT_TRUE(contiguous.beginCapture());
        grid.record(Role::Attention, stream_, generation);
        grid.record(Role::Post, stream_, generation);
        ASSERT_TRUE(contiguous.endCapture());
        ASSERT_TRUE(contiguous.instantiate());
        const unsigned most = unsigned(capacity);
        unsigned first = csa ? 4u * (top - 1) : hasPool ? 124u : 0u;
        for (const unsigned count : {most, 1u, std::min(3u, most), 0u, std::min(129u, most), std::min(127u, most), most})
        {
            SCOPED_TRACE(::testing::Message() << "piece of a serving request: first=" << first << " count=" << count);
            if (hasPool && first + count > unsigned(poolRows) * unsigned(ratio)) break;
            std::vector<int> pos(capacity, -1);
            std::iota(pos.begin(), pos.begin() + count, int(first));
            stage(positions, pos);
            stage(live, std::vector<int>{int(count)});
            const auto inputs = [&] {
                stage(visits, std::vector<int>(visits.count));
                stage(trunk, trunkInput);
                if (!exact) CUDA_OK(cudaMemsetAsync(postTrunk.data, 0, postTrunk.count * sizeof(float), stream_));
                for (auto *b : {&partial, &comb}) stage(*b, std::vector<float>(b->count, -43.f));
                stage(factors, std::vector<float>(factors.count, 0.375f));
                if (csa) stage(selected, std::vector<int>(selected.count, -7));
                if (csa) stage(ixQuery, std::vector<float>(ixQuery.count, -7.f));
            };
            stage(rings, ringsNow);
            if (hasPool) stage(frames, framesNow);
            for (std::size_t i = 0; i < 4; ++i) if (banks[i]->count) stage(*banks[i], carriesNow[i]);
            ASSERT_NO_FATAL_FAILURE(fromSession());
            ASSERT_NO_FATAL_FAILURE(inputs());
            ASSERT_TRUE(contiguous.launch());
            CUDA_OK(cudaStreamSynchronize(stream_));
            const auto expected = results();
            ASSERT_NO_FATAL_FAILURE(inputs());
            ASSERT_TRUE(served.launch());
            CUDA_OK(cudaStreamSynchronize(stream_));
            const auto actual = results();
            const auto same = [](const auto &x, const auto &y) { return x.size() == y.size() && !std::memcmp(x.data(), y.data(), x.size() * sizeof(x[0])); };
            EXPECT_TRUE(same(std::get<0>(actual), std::get<0>(expected))) << "attention partial";
            EXPECT_TRUE(same(std::get<1>(actual), std::get<1>(expected))) << "residual trunk";
            EXPECT_TRUE(same(std::get<2>(actual), std::get<2>(expected))) << "write factors";
            EXPECT_TRUE(same(std::get<3>(actual), std::get<3>(expected))) << "combination";
            EXPECT_TRUE(same(std::get<4>(actual), std::get<4>(expected))) << "shortlist";
            toSession();
            EXPECT_TRUE(download(rings) == ringsNow) << "raw windows of the seats";
            if (hasPool) { EXPECT_TRUE(download(frames) == framesNow) << "pages"; }
            for (std::size_t i = 0; i < 4; ++i) if (banks[i]->count) { EXPECT_TRUE(same(download(*banks[i]), carriesNow[i])) << "carry bank " << i; }
            if (HasFailure()) break;
            first += count;
        }
    }
    if (keptPost)
    {
        // The same layer when the head reads one row: every key, pool and carry word as before, and row n - 1 of everything that the
        // post grid reads at position zero, bit for bit. Both launches start from the same state.
        DeviceBuffer<int> tokens(capacity);
        std::vector<int> tokenIDs(capacity);
        for (int r = 0; r < capacity; ++r) tokenIDs[r] = capacity - 1 - r; // Inside the hash vocabulary, different in every row.
        stage(tokens, tokenIDs);
        const Grid::TerminalRow row{keptRow->data, tokens.data};
        EXPECT_THROW(Grid(device, rows, positions.data, csa, csa ? Grid::WoCut::JoinedIndexed : Grid::WoCut::JoinedWindow,
            family, binding.queryImage, row), std::invalid_argument);
        Grid kept(device, rows, positions.data, csa, hasPool ? Grid::WoCut::JoinedDecoded : Grid::WoCut::JoinedTerminalWindow,
            family, binding.queryImage, row);
        ASSERT_TRUE(kept.keepsTerminalRow() && !grid.keepsTerminalRow());
        EXPECT_EQ(grid.rowsBehindAttention().captureIdentity(), rows.captureIdentity());
        EXPECT_EQ(kept.rowsBehindAttention().countOwner(), keptRow->data);
        EXPECT_EQ(kept.rowsBehindAttention().physicalRows(), rows.physicalRows());
        EXPECT_NE(kept.captureSignature(Role::Attention), grid.captureSignature(Role::Attention));
        EXPECT_THROW(kept.bind(post, stream_, generation), std::invalid_argument); // It counts the whole chunk.
        kept.bind(*keptPost, stream_, generation);
        kept.bind(ingress, stream_, generation);
        kept.bind(native, stream_, generation);
        ll::CUDAGraphCapture shortened(stream_, ordinal);
        ASSERT_TRUE(shortened.beginCapture());
        kept.record(Role::Attention, stream_, generation);
        kept.record(Role::Post, stream_, generation);
        ASSERT_TRUE(shortened.endCapture());
        ASSERT_TRUE(shortened.instantiate());
        EXPECT_EQ(shortened.loweredLiveLaunchSiteCount(), 2u);
        const auto state = [&] {
            return std::tuple{download(ring), download(pool), download(carry), download(carryScores),
                download(ixPool), download(ixCarry), download(ixCarryScores)};
        };
        const auto restore = [&](const auto &saved) {
            stage(ring, std::get<0>(saved)); stage(pool, std::get<1>(saved)); stage(carry, std::get<2>(saved));
            stage(carryScores, std::get<3>(saved)); stage(ixPool, std::get<4>(saved)); stage(ixCarry, std::get<5>(saved));
            stage(ixCarryScores, std::get<6>(saved));
        };
        // The post grid's own input is independent of this layer and updated in place: its terminal FP32 result is no BF16 input.
        const auto fresh = [&] {
            stage(trunk, trunkInput);
            stage(visits, std::vector<int>(visits.count));
            CUDA_OK(cudaMemsetAsync(postTrunk.data, 0, postTrunk.count * sizeof(float), stream_));
        };
        for (auto *b : {&ring, &pool, &ixPool}) if (b->count) stage(*b, std::vector<std::uint8_t>(b->count));
        for (auto *b : {&carry, &carryScores, &ixCarry, &ixCarryScores}) if (b->count) stage(*b, std::vector<float>(b->count));
        unsigned first = csa ? 4u * (top - 1) : 0u;
        for (const unsigned count : {256u, 1u, 2u, 129u, 128u, 0u, 127u, 64u, 65u, 256u})
        {
            SCOPED_TRACE(::testing::Message() << "terminal row: first=" << first << " count=" << count);
            std::vector<int> pos(capacity, -1);
            std::iota(pos.begin(), pos.begin() + count, int(first));
            stage(positions, pos);
            stage(live, std::vector<int>{int(count)});
            const auto before = state();
            ASSERT_NO_FATAL_FAILURE(fresh());
            ASSERT_TRUE(joined.launch());
            CUDA_OK(cudaStreamSynchronize(stream_));
            const auto after = state();
            const std::tuple full{download(partial), download(trunk), download(factors), download(comb)};
            restore(before);
            ASSERT_NO_FATAL_FAILURE(fresh());
            for (auto *b : {&partial, &factors, &comb}) stage(*b, std::vector<float>(b->count, -43.f));
            stage(*keptRow, std::vector<int>{-1, -1});
            ASSERT_TRUE(shortened.launch());
            CUDA_OK(cudaStreamSynchronize(stream_));
            observedGrids(visits, GridPhase::Prefill, int(count));
            ASSERT_TRUE(state() == after) << "raw ring, pools or carried compressor state";
            const auto published = download(*keptRow);
            ASSERT_EQ(published[0], count ? 1 : 0);
            ASSERT_EQ(published[1], count ? tokenIDs[count - 1] : 0);
            if (!count) continue;
            const auto same = [&](const auto &got, const auto &want, std::size_t width) {
                return std::memcmp(got.data(), want.data() + (count - 1) * width, width * sizeof(float)) == 0;
            };
            EXPECT_TRUE(same(download(partial), std::get<0>(full), hidden)) << "attention partial";
            EXPECT_TRUE(same(download(trunk), std::get<1>(full), copies * hidden)) << "residual trunk";
            EXPECT_TRUE(same(download(factors), std::get<2>(full), copies)) << "write factors";
            EXPECT_TRUE(same(download(comb), std::get<3>(full), copies * copies)) << "combination";
            first += count;
        }
    }
    // A second capture isolates the selector. Preserve all cooperative node
    // handles, replacing only this witness graph's work kernels after capture.
    // The root of a mapped cohort lets the same selector size its hand-over to the CPU experts. That role is a
    // probe from the start: its first argument, the lane array, is where the probe writes the submitted shape.
    ll::CUDAGraphCapture witness(stream_, ordinal);
    DeviceBuffer<unsigned> submitted(18);
    constexpr unsigned handoverResident = 5;
    Grid handing(device, rows, positions.data, csa, woCut, family, binding.queryImage);
    handing.declareCpuHandover();
    handing.bind(post, stream_, generation);
    handing.bind(ingress, stream_, generation);
    handing.bind(native, stream_, generation);
    EXPECT_THROW(handing.record(Role::Attention, stream_, generation), std::invalid_argument) << "the third role is missing";
    ll::cuda_moe_packet::PrefillCpuHandoverProgram handover{};
    handover.arguments.lanes = reinterpret_cast<const ll::cuda_moe_packet::PrefillCpuHandoverLane *>(submitted.data + 12);
    handover.arguments.liveRows = live.data;
    handover.arguments.capacity = capacity;
    handover.arguments.resident = handoverResident;
    handover.function = backend::test_detail::submittedGridProbeEntry();
    handover.threads = 256;
    handing.bind(handover, stream_);
    ASSERT_TRUE(witness.beginCapture());
    handing.record(Role::Attention, stream_, generation);
    handing.record(Role::Post, stream_, generation);
    handing.recordCpuHandover(stream_);
    ASSERT_TRUE(witness.endCapture());
    // One selector and three work nodes. With two collectives, and two inbound kernels behind the CPU, a
    // layer of the first GPU then has eight, which is the engine's budget per layer. Capacity 1 is included.
    std::vector<ll::GPUGraphKernelNodeInfo> layerKernels;
    std::string inventoryError;
    ASSERT_TRUE(witness.inspectKernelNodes(layerKernels, &inventoryError)) << inventoryError;
    EXPECT_EQ(layerKernels.size(), 4u);
    ASSERT_NO_FATAL_FAILURE(backend::test_detail::installPreSumWitness(witness.graph(), submitted.data,
        general || variable || nativeWo ? "selectJoinedGeneralPrefillLayer" : exact ? "selectJoinedExactPrefillLayer" : "selectJoinedPrefillLayer",
        nativeWo ? "countedNativeWoPreAttention" : general || variable ? "countedGeneralPreAttention" :
            csa ? "countedSelectedPreAttention" : "countedUnindexedPreAttention",
        [exact](std::string_view name) {
            return exact ? (name.contains("nativePrefillPairedSharedPostAttentionKernel") ||
                name.contains("nativePrefillInlinePostAttentionKernel")) : name.contains("groupedBF16SharedFP8Post");
        }));
    ASSERT_TRUE(witness.instantiate());
    for (int count : {capacity, 1, 0, std::min(7, capacity), capacity})
    {
        std::vector<int> pos(capacity, -1);
        std::iota(pos.begin(), pos.begin() + count, 0);
        stage(positions, pos);
        stage(live, std::vector<int>{count});
        stage(submitted, std::vector<unsigned>(submitted.count));
        ASSERT_TRUE(witness.launch());
        CUDA_OK(cudaStreamSynchronize(stream_));
        const auto actual = download(submitted);
        // Original HC K16384 packs 64 eight-warp CTAs per row. The
        // HCA/CSA cases retain all 24 FP32 mixer weight rows instead.
        // Native window Wo-A has 128 independent output tiles, even for one row.
        const auto peak = general && !hasPool ? std::max(unsigned(count) * 64u, nativeWo ? 128u : 0u) : 384u;
        const auto generalBlocks = std::min(resident / 2, peak);
        EXPECT_EQ(actual[0], count ? (general || variable || nativeWo ? generalBlocks : resident) : 0u);
        EXPECT_EQ(actual[3], count ? 256u : 0u);
        // Six unweighted H4096 slots per row dominate the exact mapped
        // member (96 CTAs/row vs 64 per M32 panel for its shared Down).
        const auto mappedBlocks = std::min(resident / 2, unsigned(count) * 6u * hidden / 256u);
        EXPECT_EQ(actual[6], exact ? mappedBlocks : groupedPostLiveBlocks(count, resident / 2));
        EXPECT_EQ(actual[9], count ? (exact ? 256u : kGroupedBF16PostThreads) : 0u);
        // An empty chunk still owes the CPU services their releases.
        EXPECT_EQ(actual[12], std::clamp(unsigned(count), 1u, handoverResident));
        EXPECT_EQ(actual[15], 256u);
    }
    grid.retire(Role::Ingress);
    EXPECT_THROW(grid.record(Role::Attention, stream_, generation), std::invalid_argument);
}
