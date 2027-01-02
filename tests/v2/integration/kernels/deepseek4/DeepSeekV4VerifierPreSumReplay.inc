/** @file DeepSeekV4VerifierPreSumReplay.inc
 * @brief The verifier's first-half grid against ordinary decode, one row after another.
 *
 * The reference is the one-row grid of ordinary decode. It runs once per row on its own copy of the committed state and
 * commits each row, as serial decode does. The joined grid sees all rows at once and only reads its committed state. Every
 * output row must be equal byte for byte, and every pending record must equal what serial decode committed.
 *
 * The same rows then run as those of a serving session, whose seats have rings, carries and pages of their own. The output
 * projection has a launch of its own there, or is joined to the grid of the attention. Both forms must write the same bytes.
 */
#if CUDART_VERSION >= 13000
TEST_F(DeepSeekV4CUDAKernels, VerifierPreSumReplay)
{
    namespace backend = llaminar2::deepseek4::cuda;
    namespace projection = llaminar2::cuda;
    using Encoding = projection::FloatingDecodeProjection::Encoding;
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    const auto device = llaminar2::DeviceId::cuda(ordinal);
    ASSERT_NE(llaminar2::getBackendFor(device), nullptr);
    ASSERT_TRUE(projection::prepareNativeIQGridTablesCUDA(ordinal));
    enum class Storage { FP32, BF16, Q8 };
    // The wide geometry has the K extents of the BF16 row tiles; the narrow one always takes the general entry.
    const auto replay = [&]<int hidden, int queryRank, int rank, bool RowTiles>(std::initializer_list<Storage> storages) {
    // Twenty heads fill one head tile and part of a second one. Every width is at most one compressor carry.
    constexpr int hc = 4, mixWidth = (hc + 2) * hc, heads = 20, dim = 128, ropeDim = 64;
    constexpr int groups = 2, groupWidth = heads * dim / groups, reduction = groups * rank;
    constexpr int indexHeads = 20, indexDim = 128, window = 128, topK = 128, context = 4096, maxRows = 6;
    constexpr std::uint64_t generation = 23u;
    constexpr float guard = -911.f, eps = 1e-6f;
    const PackedKVEntryFormat record{dim, ropeDim};
    const PackedIndexerKeyFormat indexRecord{indexDim};
    const auto rope = RopePolicy::make(ropeDim, 10000.f, 0, 1.f, 32.f, 1.f);
    const auto none = llaminar2::NativeCoResidencyReservation::none();
    const float scale = 1.f / std::sqrt(float(dim)), indexScale = 1.f / std::sqrt(float(indexDim) * indexHeads);

    DeviceBuffer<float> mixScale(3), mixBase(mixWidth), gain(hidden), sinks(heads);
    upload(mixScale, std::vector<float>{0.25f, 0.125f, 0.5f});
    upload(mixBase, randomVector(mixWidth, 301, 0.125f));
    upload(gain, std::vector<float>(hidden, 0.875f));
    upload(sinks, randomVector(heads, 302, 0.125f));

    // Rows of one transaction have different split counts where the ratio-128 pool completes.
    static_assert(verifierSparseRowSplits(0, window, 0, 0).liveSplits == 1 && verifierSparseRowSplits(126, window, 128, 0).liveSplits == 4 &&
        verifierSparseRowSplits(127, window, 128, 0).liveSplits == 3);

    for (const auto storage : storages)
    for (const int ratio : {0, 128, 4})
    {
        SCOPED_TRACE(::testing::Message() << "storage " << int(storage) << ", ratio " << ratio);
        const bool selects = ratio == 4;
        const CompressorGeometry main{ratio ? ratio : 4, dim, context / (ratio ? ratio : 4), CompressedStream::Attention, ropeDim};
        const CompressorGeometry index{4, indexDim, context / 4, CompressedStream::Indexer, 0, IndexerStorage::MXFP4};
        // One matrix per projection role, kept alive with its prepared form.
        struct Matrix
        {
            std::unique_ptr<DeviceBuffer<float>> floats;
            std::unique_ptr<DeviceBuffer<std::uint16_t>> halves;
            std::unique_ptr<llaminar2::TensorBase> source;
            llaminar2::test::GpuPreparedGemm prepared;
            projection::DecodeProjectionWeights weights;
        };
        std::vector<std::unique_ptr<Matrix>> matrices;
        const auto matrix = [&](int n, int k, bool packs = true) {
            auto m = std::make_unique<Matrix>();
            const auto seed = 310u + static_cast<unsigned>(matrices.size());
            const auto values = randomVector(std::size_t(n) * k, seed, 1.f / std::sqrt(float(k)));
            if (storage == Storage::Q8 && packs)
            {
                m->source = llaminar2::test::TestTensorFactory::createQ8_0Random({std::size_t(n), std::size_t(k)}, seed);
                m->prepared = llaminar2::test::makeGpuPreparedGemm(m->source.get(), device, "dsv4.verifier_presum." + std::to_string(seed));
                llaminar2::DeviceNativeQuantisedMatrixDesc desc;
                if (!m->prepared.kernel->inspectPreparedNativeQuantisedMatrixDesc(desc)) throw std::runtime_error("no prepared Q8 matrix");
                m->weights = projection::NativeDecodeProjection{desc};
            }
            else if (storage == Storage::BF16)
            {
                std::vector<std::uint16_t> words(values.size());
                for (std::size_t i = 0; i < words.size(); ++i) words[i] = static_cast<std::uint16_t>(qat::bitsOf(values[i]) >> 16);
                m->halves = std::make_unique<DeviceBuffer<std::uint16_t>>(words.size());
                upload(*m->halves, words);
                m->weights = projection::FloatingDecodeProjection{Encoding::BF16, m->halves->data, n, k};
            }
            else
            {
                m->floats = std::make_unique<DeviceBuffer<float>>(values.size());
                upload(*m->floats, values);
                m->weights = projection::FloatingDecodeProjection{Encoding::FP32, m->floats->data, n, k};
            }
            matrices.push_back(std::move(m));
            return matrices.back()->weights;
        };
        const auto mixW = matrix(mixWidth, hc * hidden, false), queryAW = matrix(queryRank, hidden), queryBW = matrix(heads * dim, queryRank),
            rawW = matrix(dim, hidden), mainKVW = matrix(main.projectionWidth(), hidden), mainScoreW = matrix(main.projectionWidth(), hidden),
            indexKVW = matrix(index.projectionWidth(), hidden), indexScoreW = matrix(index.projectionWidth(), hidden),
            indexWeightW = matrix(indexHeads, hidden), indexQueryW = matrix(indexHeads * indexDim, queryRank), outputW = matrix(hidden, reduction);
        // The grouped half of the output projection reads GGUF blocks or plain floating rows.
        const auto groupedCells = std::size_t(reduction) * groupWidth;
        const auto groupedValues = randomVector(groupedCells, 340, 0.03125f);
        DeviceBuffer<std::uint8_t> groupedBytes(groupedCells * 4);
        std::vector<std::uint8_t> groupedHost(groupedBytes.count);
        if (storage == Storage::FP32) std::memcpy(groupedHost.data(), groupedValues.data(), groupedHost.size());
        for (std::size_t i = 0; storage == Storage::BF16 && i < groupedCells; ++i)
        {
            const auto word = static_cast<std::uint16_t>(qat::bitsOf(groupedValues[i]) >> 16);
            std::memcpy(groupedHost.data() + 2 * i, &word, 2);
        }
        for (std::size_t i = 0; storage == Storage::Q8 && i < groupedCells / 32 * math::kQ8BlockBytes; ++i)
        {
            const auto lane = i % math::kQ8BlockBytes;
            groupedHost[i] = lane == 0 ? 0u : lane == 1 ? 0x14u : static_cast<std::uint8_t>(i * 13u);
        }
        upload(groupedBytes, groupedHost);
        const auto groupedFormat = storage == Storage::FP32 ? WeightFormat::FP32 : storage == Storage::BF16 ? WeightFormat::BF16 : WeightFormat::Q8_0;
        DeviceBuffer<float> mainBias(main.ratio * main.projectionWidth()), indexBias(4 * index.projectionWidth());
        upload(mainBias, randomVector(mainBias.count, 341, 0.125f));
        upload(indexBias, randomVector(indexBias.count, 342, 0.125f));

        /** Activations of @p n rows and one set of committed banks. */
        struct Side
        {
            explicit Side(int n, const CompressorGeometry &m, const CompressorGeometry &i, const PackedKVEntryFormat &f)
                : rows(n), positions(n), trunk(n * hc * hidden), mixes(n * mixWidth), normalized(n * hidden), post(n * hc), comb(n * hc * hc),
                  queryA(n * queryRank), queryB(n * heads * dim), raw(n * dim), mainKV(n * m.projectionWidth()), mainScore(mainKV.count),
                  indexKV(n * i.projectionWidth()), indexScore(indexKV.count), indexWeight(n * indexHeads), indexQuery(n * indexHeads * indexDim),
                  ffn(n * hidden), routed(n * hidden), attention(n * heads * dim), low(n * reduction), output(n * hidden),
                  scores(n * (context / 4)), partial(deepSeekV4SparseAttentionPartialElements(heads, dim) * n), selected(n * topK),
                  codes(n * 256), scales(n * 8), ring(window * f.entryBytes()), pool(m.poolRows * m.entryBytes()), indexPool(i.poolRows * i.entryBytes()),
                  carryKV(m.stateRows() * m.projectionWidth()), carryScore(carryKV.count), indexCarryKV(i.stateRows() * i.projectionWidth()),
                  indexCarryScore(indexCarryKV.count) {}
            int rows;
            DeviceBuffer<int> positions;
            DeviceBuffer<float> trunk, mixes, normalized, post, comb, queryA, queryB, raw, mainKV, mainScore, indexKV, indexScore, indexWeight,
                indexQuery, ffn, routed, attention, low, output, scores, partial;
            DeviceBuffer<int> selected;
            DeviceBuffer<std::int8_t> codes;
            DeviceBuffer<float> scales;
            DeviceBuffer<std::uint8_t> ring, pool, indexPool;
            DeviceBuffer<float> carryKV, carryScore, indexCarryKV, indexCarryScore;
        };
        const auto ingress = [&](Side &s) {
            const RowExtent e{s.rows, nullptr};
            backend::DecodeIngressBinding b{
                .mixes = {mixW, s.mixes.data, mixWidth},
                .read = {.extent = e, .hc = hc, .hidden = hidden, .trunk = s.trunk.data, .mixes = s.mixes.data, .scale = mixScale.data,
                    .base = mixBase.data, .gain = gain.data, .output = s.normalized.data, .post = s.post.data, .comb = s.comb.data},
                .queryA = {queryAW, s.queryA.data, queryRank},
                .queryBottleneck = {e, 1, queryRank, true, eps, gain.data, RopePolicy{.ropeDim = 0}, false, ActivationQuant::None, s.positions.data, s.queryA.data},
                .queryB = {queryBW, s.queryB.data, heads * dim},
                .queryFinish = {e, heads, dim, true, eps, nullptr, rope, false, ActivationQuant::None, s.positions.data, s.queryB.data},
                .rawKV = {rawW, s.raw.data, dim},
                .rawFinish = {e, 1, dim, true, eps, gain.data, rope, false, ActivationQuant::FP8NopeBF16Rope, s.positions.data, s.raw.data}};
            if (ratio) b.compressor = backend::DecodeCompressorInputs{{mainKVW, s.mainKV.data, main.projectionWidth()}, {mainScoreW, s.mainScore.data, main.projectionWidth()}};
            if (selects)
                b.indexer = backend::DecodeIndexerInputs{{{indexKVW, s.indexKV.data, index.projectionWidth()}, {indexScoreW, s.indexScore.data, index.projectionWidth()}},
                    {indexWeightW, s.indexWeight.data, indexHeads}, {indexQueryW, s.indexQuery.data, indexHeads * indexDim},
                    {e, indexHeads, indexDim, false, eps, nullptr, rope, false, ActivationQuant::HadamardFP4, s.positions.data, s.indexQuery.data}};
            if (storage == Storage::Q8) b.codes = {s.codes.data, s.codes.count}, b.scales = {s.scales.data, s.scales.count};
            // Ratio-4 layers follow a mapped layer, whose routed sum arrives apart from the shared one.
            b.priorFFN = backend::IngressFFN{{e, hc, hidden, s.ffn.data, s.post.data, s.comb.data, s.trunk.data, s.trunk.data}, selects ? s.routed.data : nullptr};
            return b;
        };
        const auto lastProjection = [&](Side &s) {
            backend::AttentionOutputPartialBinding b{{{s.rows, nullptr}, groups, rank, groupWidth, groupedFormat, groupedBytes.data, s.attention.data, s.low.data},
                outputW, {s.output.data, s.output.count}, hidden, {}, {}};
            if (storage == Storage::Q8) b.codes = {s.codes.data, std::size_t(s.rows) * reduction}, b.scales = {s.scales.data, std::size_t(s.rows) * reduction / 32};
            return b;
        };

        // Serial decode: one grid per row, which also commits the row.
        Side serial(1, main, index, record);
        auto first = ingress(serial);
        const RowExtent one{1, nullptr};
        if (ratio)
            first.compressor->state = backend::IngressCompactStateBinding{{one, main, serial.positions.data, serial.mainKV.data, serial.mainScore.data, mainBias.data,
                serial.carryKV.data, serial.carryScore.data, gain.data, eps, rope, serial.pool.data}, serial.carryKV.data, serial.carryScore.data};
        if (selects)
            first.indexer->compressor.state = backend::IngressCompactStateBinding{{one, index, serial.positions.data, serial.indexKV.data, serial.indexScore.data,
                indexBias.data, serial.indexCarryKV.data, serial.indexCarryScore.data, gain.data, eps, rope, serial.indexPool.data}, serial.indexCarryKV.data, serial.indexCarryScore.data};
        backend::NativeAttentionBinding attend{llaminar2::DeviceRowRange::fullyActive(1),
            {one, heads, record, window, ratio, selects ? topK : 0, selects ? CompressedAccess::Selected : ratio ? CompressedAccess::All : CompressedAccess::None,
             scale, rope, serial.positions.data, serial.queryB.data, serial.raw.data, serial.ring.data, ratio ? serial.pool.data : nullptr,
             selects ? serial.selected.data : nullptr, sinks.data, serial.attention.data, serial.partial.data, kDeepSeekV4SparseAttentionChunks},
            {one, record, window, serial.positions.data, serial.raw.data, serial.ring.data}, std::nullopt, backend::NativeAttentionPhase::FixedDecodeProjectionOwnsRaw};
        if (selects)
        {
            attend.indexer = IndexerTopKArgs{one, indexHeads, indexRecord, 4, topK, context / 4, 1, serial.positions.data, serial.indexQuery.data,
                serial.indexWeight.data, indexScale, serial.indexPool.data, serial.scores.data, serial.selected.data};
            attend.admittedContext = context;
        }
        auto last = lastProjection(serial);
        last.raw = attend.raw;
        const auto ordinary = backend::NativeAttentionProgram::preparePreSum(device, first, attend, last, generation, none, DecodeAttentionLayout::GeneralPreSum);
        llaminar2::CUDAGraphCapture reference(stream_, ordinal);
        ASSERT_TRUE(reference.beginCapture());
        ordinary.record(stream_, generation);
        ASSERT_TRUE(reference.endCapture() && reference.instantiate());

        const auto ringSeed = randomVector(window * dim, 350, 0.0625f);
        std::vector<std::uint8_t> ring(window * record.entryBytes()), pool(std::size_t(main.poolRows) * main.entryBytes()),
            indexPool(std::size_t(index.poolRows) * index.entryBytes());
        for (int i = 0; i < window; ++i) qat::packKVEntry(record, ringSeed.data() + i * dim, ring.data() + i * record.entryBytes());
        const auto poolSeed = randomVector(std::size_t(main.poolRows) * dim, 351, 0.0625f), indexSeed = randomVector(std::size_t(index.poolRows) * indexDim, 352, 0.0625f);
        for (int i = 0; ratio && i < main.poolRows; ++i) qat::packKVEntry(record, poolSeed.data() + i * dim, pool.data() + std::size_t(i) * main.entryBytes());
        for (int i = 0; selects && i < index.poolRows; ++i) qat::packIndexerKey(indexRecord, indexSeed.data() + i * indexDim, indexPool.data() + std::size_t(i) * index.entryBytes());
        const auto commit = [&](Side &s) {
            upload(s.ring, ring);
            upload(s.pool, pool);
            upload(s.indexPool, indexPool);
            unsigned seed = 360;
            for (auto *b : {&s.carryKV, &s.carryScore, &s.indexCarryKV, &s.indexCarryScore}) upload(*b, randomVector(b->count, seed++, 0.25f));
        };
        const auto bytesOf = [&](const auto &buffer) {
            const auto v = download(buffer);
            std::vector<std::uint8_t> out(v.size() * sizeof(v[0]));
            std::memcpy(out.data(), v.data(), out.size());
            return out;
        };

        for (const int rows : {1, 2, 3, maxRows})
        {
            SCOPED_TRACE(::testing::Message() << "rows " << rows);
            Side grouped(rows, main, index, record);
            const auto pendingSlots = [&](int cadence) { return std::size_t(1 + (rows - 1) / cadence); };
            DeviceBuffer<int> frontier(1);
            DeviceBuffer<std::uint8_t> pendingRaw(rows * record.entryBytes()), pendingPool(pendingSlots(main.ratio) * main.entryBytes()),
                pendingIndex(pendingSlots(4) * index.entryBytes());
            backend::VerifierBankBinding banks{.raw = {rows, record, grouped.raw.data, pendingRaw.data},
                .sparse = {rows, context, window, heads, record, scale, rope, ratio, selects ? topK : 0, frontier.data, grouped.queryB.data, grouped.raw.data, sinks.data,
                    grouped.ring.data, pendingRaw.data, ratio ? grouped.pool.data : nullptr, ratio ? pendingPool.data : nullptr, selects ? grouped.selected.data : nullptr,
                    grouped.attention.data, grouped.partial.data}};
            if (ratio)
                banks.attention = DeepSeekV4CUDAVerifierCompressor{rows, context, main, frontier.data, grouped.mainKV.data, grouped.mainScore.data, mainBias.data,
                    grouped.carryKV.data, grouped.carryScore.data, gain.data, eps, rope, pendingPool.data};
            if (selects)
            {
                banks.indexer = DeepSeekV4CUDAVerifierCompressor{rows, context, index, frontier.data, grouped.indexKV.data, grouped.indexScore.data, indexBias.data,
                    grouped.indexCarryKV.data, grouped.indexCarryScore.data, gain.data, eps, rope, pendingIndex.data};
                banks.select = DeepSeekV4CUDAVerifierIndexer{rows, context, indexHeads, indexRecord, topK, indexScale, frontier.data, grouped.indexQuery.data,
                    grouped.indexWeight.data, grouped.indexPool.data, pendingIndex.data, grouped.scores.data, grouped.selected.data};
            }
            const auto projections = ingress(grouped);
            const auto output = lastProjection(grouped);
            const auto prepare = [&](const auto &b, const auto &o) {
                return backend::VerifierPreSumProgram::prepare(device, projections, std::nullopt, b, o, generation, none);
            };
            auto foreign = banks;
            foreign.sparse.chunkKV = grouped.queryB.data;
            EXPECT_THROW((void)prepare(foreign, output), std::invalid_argument);
            foreign = banks;
            foreign.raw.rows = rows + 1;
            EXPECT_THROW((void)prepare(foreign, output), std::invalid_argument);
            if (ratio)
            {
                foreign = banks;
                foreign.attention.reset();
                EXPECT_THROW((void)prepare(foreign, output), std::invalid_argument);
            }
            auto detached = output;
            detached.lowRank.input = grouped.queryB.data;
            EXPECT_THROW((void)prepare(banks, detached), std::invalid_argument);
            const auto program = prepare(banks, output);
            ASSERT_EQ(program.usesRowTiles(), RowTiles);
            llaminar2::CUDAGraphCapture joined(stream_, ordinal);
            ASSERT_TRUE(joined.beginCapture());
            program.record(stream_, generation);
            ASSERT_TRUE(joined.endCapture() && joined.instantiate());
            ASSERT_EQ(joined.computeNodeCount(), 1u);
            ASSERT_EQ(joined.loweredLiveLaunchSiteCount(), 0u);

            // The serving forms of the same rows: one seat for each row, or all rows in one seat. Seats do not stand in row order.
            constexpr unsigned seatCount = maxRows + 1, pageTokens = 128, seatPages = context / pageTokens;
            struct Seats
            {
                Side side;
                DeviceBuffer<std::uint32_t> seat;
                DeviceBuffer<std::uint8_t> ring, pool, indexPool, pendingRaw;
                DeviceBuffer<float> carryKV, carryScore, indexCarryKV, indexCarryScore;
                Seats(int n, const CompressorGeometry &m, const CompressorGeometry &i, const PackedKVEntryFormat &f)
                    : side(n, m, i, f), seat(n), ring(seatCount * side.ring.count), pool(seatCount * side.pool.count), indexPool(seatCount * side.indexPool.count),
                      pendingRaw(n * f.entryBytes()), carryKV(seatCount * side.carryKV.count), carryScore(carryKV.count),
                      indexCarryKV(seatCount * side.indexCarryKV.count), indexCarryScore(indexCarryKV.count) {}
            };
            DeviceBuffer<llaminar2::serving_pages::PageEntry> pageTable(seatCount * seatPages);
            {
                std::vector<llaminar2::serving_pages::PageEntry> entries;
                for (unsigned i = 0; i < pageTable.count; ++i) entries.push_back(llaminar2::serving_pages::PageEntry::make(llaminar2::serving_pages::PagePlace::Resident, i));
                upload(pageTable, entries);
            }
            const auto paged = [&](std::uint8_t *frames, const CompressorGeometry &g) {
                const auto bytes = static_cast<std::uint32_t>(g.entryBytes()), ratioOf = static_cast<std::uint32_t>(g.ratio);
                return PagedEntries::of(frames, 0, std::uint64_t(pageTokens / ratioOf) * bytes, pageTable.data, seatPages, bytes, pageTokens, ratioOf);
            };
            const auto serve = [&](Seats &s, unsigned width, bool joins) {
                const auto carry = [&](const CompressorGeometry &g, float *kv, float *score, const float *bias) {
                    return DeepSeekV4CUDADecodeRowsCarry{g, eps, rope, kv, score, bias, gain.data, nullptr, nullptr, nullptr};
                };
                DeepSeekV4CUDAVerifierDecodeRows layer{};
                layer.rows = rows; layer.contextLimit = context; layer.window = window; layer.heads = heads; layer.ratio = ratio;
                layer.format = record; layer.scale = scale; layer.rope = rope;
                layer.query = s.side.queryB.data; layer.currentKeys = s.side.raw.data; layer.sinks = sinks.data;
                layer.output = s.side.attention.data; layer.partial = s.side.partial.data;
                layer.attentionCarry = ratio != 0; layer.indexerCarry = layer.index = selects;
                PreAttentionSeats seats{.seat = s.seat.data, .ring = s.ring.data};
                if (ratio)
                {
                    layer.attention = carry(main, s.side.mainKV.data, s.side.mainScore.data, mainBias.data);
                    seats.attention = {s.carryKV.data, s.carryScore.data, paged(s.pool.data, main)};
                }
                if (selects)
                {
                    layer.indexer = carry(index, s.side.indexKV.data, s.side.indexScore.data, indexBias.data);
                    seats.indexer = {s.indexCarryKV.data, s.indexCarryScore.data, paged(s.indexPool.data, index)};
                    layer.shortlist = {indexHeads, topK, context, indexRecord, indexScale, s.side.indexQuery.data, s.side.indexWeight.data, s.side.scores.data, s.side.selected.data};
                }
                return backend::VerifierPreSumProgram::prepareServing(device, ingress(s.side), std::nullopt,
                    {.layer = layer, .seats = seats, .seatWidth = width, .pendingRaw = s.pendingRaw.data, .joinsOutput = joins}, lastProjection(s.side), generation, none);
            };
            Seats separate(rows, main, index, record), together(rows, main, index, record);
            std::vector<std::pair<unsigned, std::array<std::unique_ptr<llaminar2::CUDAGraphCapture>, 2>>> serving;
            for (const unsigned width : rows == 1 ? std::vector<unsigned>{1u} : std::vector<unsigned>{1u, unsigned(rows)})
            {
                auto &[of, graphs] = serving.emplace_back();
                of = width;
                for (const bool joins : {false, true})
                {
                    auto &graph = graphs[joins] = std::make_unique<llaminar2::CUDAGraphCapture>(stream_, ordinal);
                    const auto form = serve(joins ? together : separate, width, joins);
                    ASSERT_TRUE(graph->beginCapture());
                    form.record(stream_, generation);
                    ASSERT_TRUE(graph->endCapture() && graph->instantiate());
                    ASSERT_EQ(graph->computeNodeCount(), joins ? 2u : 3u);
                }
            }

            // One graph, many frontiers: before the first interval, at every kind of completion, across the ring's wrap, and back.
            // Zero activations give every visible index key the same score, so the selection must keep ascending IDs.
            struct Frontier { int start; bool ties; };
            constexpr std::array tape{Frontier{0, false}, Frontier{2, false}, Frontier{3, false}, Frontier{13, false}, Frontier{15, false},
                Frontier{30, false}, Frontier{124, false}, Frontier{127, false}, Frontier{253, false}, Frontier{1021, false},
                Frontier{1021, true}, Frontier{3, false}, Frontier{0, false}};
            for (const auto &[start, ties] : tape)
            {
                SCOPED_TRACE(::testing::Message() << "start " << start << (ties ? ", equal scores" : ""));
                commit(serial);
                commit(grouped);
                std::vector<int> positions(rows);
                std::iota(positions.begin(), positions.end(), start);
                upload(grouped.positions, positions);
                upload(frontier, std::vector<int>{start});
                auto trunk = randomVector(grouped.trunk.count, 370 + start, 0.25f), ffn = randomVector(grouped.ffn.count, 371 + start, 0.125f),
                    routed = randomVector(grouped.routed.count, 372 + start, 0.125f);
                const auto post = randomVector(grouped.post.count, 373 + start, 0.5f), comb = randomVector(grouped.comb.count, 374 + start, 0.25f);
                if (ties) for (auto *v : {&trunk, &ffn, &routed}) std::ranges::fill(*v, 0.0f);
                upload(grouped.trunk, trunk);
                upload(grouped.ffn, ffn);
                upload(grouped.routed, routed);
                upload(grouped.post, post);
                upload(grouped.comb, comb);
                for (auto *b : {&grouped.attention, &grouped.low, &grouped.output, &grouped.partial, &grouped.scores}) upload(*b, std::vector<float>(b->count, guard));
                upload(grouped.selected, std::vector<int>(grouped.selected.count, -7));
                for (auto *b : {&pendingRaw, &pendingPool, &pendingIndex}) upload(*b, std::vector<std::uint8_t>(b->count, 0x5a));
                const auto committed = [&] {
                    std::vector<std::uint8_t> all;
                    for (auto *b : {&grouped.ring, &grouped.pool, &grouped.indexPool}) { const auto v = bytesOf(*b); all.insert(all.end(), v.begin(), v.end()); }
                    for (auto *b : {&grouped.carryKV, &grouped.carryScore, &grouped.indexCarryKV, &grouped.indexCarryScore}) { const auto v = bytesOf(*b); all.insert(all.end(), v.begin(), v.end()); }
                    return all;
                };
                const auto before = committed();
                ASSERT_TRUE(joined.launch());
                EXPECT_EQ(committed(), before) << "a verifier forward may not write committed state";

                const auto row = [](const std::vector<float> &all, int r, std::size_t width) {
                    return std::vector<float>(all.begin() + r * width, all.begin() + (r + 1) * width);
                };
                for (const auto &[width, graphs] : serving)
                {
                    SCOPED_TRACE(::testing::Message() << "serving, " << width << " rows for each seat");
                    for (auto *s : {&separate, &together})
                    {
                        std::vector<std::uint32_t> seat;
                        for (unsigned request = 0; request < unsigned(rows) / width; ++request) seat.push_back((3u * request + 2u) % seatCount);
                        seat.resize(rows, ~0u); // One word for each request. Nobody may read the others.
                        upload(s->seat, seat);
                        upload(s->side.positions, positions);
                        upload(s->side.trunk, trunk); upload(s->side.ffn, ffn); upload(s->side.routed, routed); upload(s->side.post, post); upload(s->side.comb, comb);
                        for (auto *b : {&s->side.attention, &s->side.low, &s->side.output, &s->side.partial, &s->side.scores}) upload(*b, std::vector<float>(b->count, guard));
                        upload(s->side.selected, std::vector<int>(s->side.selected.count, -7));
                        upload(s->pendingRaw, std::vector<std::uint8_t>(s->pendingRaw.count, 0x5a));
                        const auto everySeat = [&](auto &bank, const auto &one) {
                            std::remove_cvref_t<decltype(one)> all;
                            for (unsigned i = 0; i < seatCount; ++i) all.insert(all.end(), one.begin(), one.end());
                            upload(bank, all);
                        };
                        everySeat(s->ring, ring); everySeat(s->pool, pool); everySeat(s->indexPool, indexPool);
                        unsigned seed = 360;
                        for (auto *b : {&s->carryKV, &s->carryScore, &s->indexCarryKV, &s->indexCarryScore}) everySeat(*b, randomVector(b->count / seatCount, seed++, 0.25f));
                    }
                    ASSERT_TRUE(graphs[0]->launch());
                    ASSERT_TRUE(graphs[1]->launch());
                    const auto equal = [&](const auto &a, const auto &b, const char *what) { EXPECT_TRUE(bytesOf(a) == bytesOf(b)) << what << ": one launch and two launches differ"; };
                    auto &a = separate.side, &b = together.side;
                    equal(a.trunk, b.trunk, "completed trunk"); equal(a.attention, b.attention, "attention"); equal(a.partial, b.partial, "split summaries");
                    equal(a.selected, b.selected, "selection"); equal(a.low, b.low, "low-rank output"); equal(a.output, b.output, "output projection");
                    equal(separate.ring, together.ring, "rings"); equal(separate.pool, together.pool, "pages"); equal(separate.indexPool, together.indexPool, "index pages");
                    equal(separate.carryKV, together.carryKV, "carried keys"); equal(separate.carryScore, together.carryScore, "carried scores");
                    equal(separate.indexCarryKV, together.indexCarryKV, "carried index keys"); equal(separate.indexCarryScore, together.indexCarryScore, "carried index scores");
                    EXPECT_TRUE(std::ranges::all_of(download(b.output), [](float x) { return x != guard && std::isfinite(x); }));
                    // Rows of one seat are those of the verifier, which serial decode checks below.
                    if (width != unsigned(rows)) continue;
                    equal(grouped.attention, b.attention, "attention of the verifier");
                    equal(grouped.output, b.output, "output of the verifier");
                }
                const auto groupedSelected = download(grouped.selected);
                for (int r = 0; r < rows; ++r)
                {
                    SCOPED_TRACE(::testing::Message() << "row " << r);
                    upload(serial.positions, std::vector<int>{start + r});
                    upload(serial.trunk, row(trunk, r, hc * hidden));
                    upload(serial.ffn, row(ffn, r, hidden));
                    upload(serial.routed, row(routed, r, hidden));
                    upload(serial.post, row(post, r, hc));
                    upload(serial.comb, row(comb, r, hc * hc));
                    ASSERT_TRUE(reference.launch());
                    const auto same = [&](const DeviceBuffer<float> &all, const DeviceBuffer<float> &single, const char *what) {
                        const auto a = download(all), b = download(single);
                        EXPECT_EQ(std::memcmp(a.data() + r * b.size(), b.data(), b.size() * sizeof(float)), 0) << what;
                    };
                    same(grouped.trunk, serial.trunk, "completed trunk");
                    same(grouped.normalized, serial.normalized, "normalized input");
                    same(grouped.post, serial.post, "post gate");
                    same(grouped.comb, serial.comb, "comb gate");
                    same(grouped.queryB, serial.queryB, "query");
                    same(grouped.raw, serial.raw, "raw key");
                    same(grouped.attention, serial.attention, "attention");
                    same(grouped.low, serial.low, "low-rank output");
                    same(grouped.output, serial.output, "output projection");
                    if (selects)
                    {
                        same(grouped.indexQuery, serial.indexQuery, "index query");
                        same(grouped.indexWeight, serial.indexWeight, "index weight");
                        const auto expected = download(serial.selected);
                        const int keep = std::min(topK, (start + r + 1) / 4);
                        for (int k = 0; k < topK; ++k)
                        {
                            EXPECT_EQ(groupedSelected[r * topK + k], k < keep ? expected[k] : -7) << "selected " << k;
                            if (ties && k < keep) EXPECT_EQ(expected[k], k) << "equal scores keep ascending IDs";
                        }
                    }
                }
                // A split without keys submits no work, so its summary keeps the guard.
                const auto partial = download(grouped.partial);
                constexpr int headGroups = 1 + (heads - 1) / kDeepSeekV4VerifierSparseHeadTile;
                constexpr auto region = std::size_t(kDeepSeekV4VerifierSparseHeadTile) * (2 + dim);
                for (int r = 0; r < rows; ++r)
                    for (int c = verifierSparseRowSplits(start + r, window, ratio, selects ? topK : 0).liveSplits; c < kDeepSeekV4SparseAttentionChunks; ++c)
                        for (int g = 0; g < headGroups; ++g)
                        {
                            const auto unused = std::span(partial).subspan(((r * headGroups + g) * std::size_t(kDeepSeekV4SparseAttentionChunks) + c) * region, region);
                            EXPECT_TRUE(std::ranges::all_of(unused, [](float x) { return x == guard; })) << "row " << r << ", empty split " << c;
                        }
                const auto output = download(grouped.output);
                EXPECT_TRUE(std::ranges::all_of(output, [](float x) { return x != guard && std::isfinite(x); }));
                // What serial decode committed for these rows is what the verifier holds as pending.
                const auto records = [&](const auto &pending, const auto &bank, std::size_t bytes, int count, const auto &slot, const char *what) {
                    const auto p = bytesOf(pending), b = bytesOf(bank);
                    for (int i = 0; i < count; ++i)
                        EXPECT_EQ(std::memcmp(p.data() + i * bytes, b.data() + slot(i) * bytes, bytes), 0) << what << " " << i;
                    if (std::size_t(count) * bytes < p.size() && p.size() == pending.count)
                        EXPECT_TRUE(std::all_of(p.begin() + count * bytes, p.end(), [](std::uint8_t x) { return x == 0x5a; })) << what << " wrote an interval that is not complete";
                };
                records(pendingRaw, serial.ring, record.entryBytes(), rows, [&](int i) { return (start + i) % window; }, "raw record");
                const auto stream = [&](const CompressorGeometry &g, const auto &kv, const auto &score, const auto &carryKV, const auto &carryScore, const auto &pending, const auto &bank) {
                    const auto slot = [&](int i) { return (start + i) % g.stateRows(); };
                    records(kv, carryKV, g.projectionWidth() * sizeof(float), rows, slot, "carried key");
                    records(score, carryScore, g.projectionWidth() * sizeof(float), rows, slot, "carried score");
                    records(pending, bank, g.entryBytes(), (start + rows) / g.ratio - start / g.ratio, [&](int i) { return start / g.ratio + i; }, "compressed record");
                };
                if (ratio) stream(main, grouped.mainKV, grouped.mainScore, serial.carryKV, serial.carryScore, pendingPool, serial.pool);
                if (selects) stream(index, grouped.indexKV, grouped.indexScore, serial.indexCarryKV, serial.indexCarryScore, pendingIndex, serial.indexPool);
            }
        }
    }
    };
    ASSERT_NO_FATAL_FAILURE((replay.template operator()<256, 256, 64, false>({Storage::FP32, Storage::BF16, Storage::Q8})));
    ASSERT_NO_FATAL_FAILURE((replay.template operator()<1024, 512, 256, true>({Storage::BF16})));
}
#endif
